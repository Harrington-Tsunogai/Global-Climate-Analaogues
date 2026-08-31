
"""GPU multi-model Wasserstein climate-analogue search (stage w1)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd_common as wd

T = wd.YEAR_COUNT
K = wd.FEATURE_COUNT
TOP_K = 50

KERNEL_SOURCE = r"""
#define T 30
#define K 36
#define BIG 1.0e30f
#define FULL 0xffffffffu

// Per-warp shared floats: cost[T*T] + u[T] + v[T] + spc[T] + sw[K]
// + 3*T ints (path, row4col, col4row) stored as float-sized slots.
#define WARP_FLOATS (T*T + 3*T + K + 3*T)

// Exact Jonker-Volgenant shortest augmenting path solver for one 30x30
// linear assignment problem, executed by one warp; the cost matrix and the
// auxiliary arrays live in shared memory. Mirrors the scipy
// linear_sum_assignment algorithm; returns the optimal total cost.
__device__ double jv30(const float* cost, float* u, float* v, float* spc,
                       int* path, int* row4col, int* col4row) {
    const int lane = threadIdx.x & 31;
    if (lane < T) {
        u[lane] = 0.0f; v[lane] = 0.0f;
        row4col[lane] = -1; col4row[lane] = -1;
    }
    __syncwarp();
    for (int currow = 0; currow < T; ++currow) {
        unsigned SC = 0u;
        unsigned SR = 0u;
        float minVal = 0.0f;
        int i = currow;
        int sink = -1;
        if (lane < T) spc[lane] = BIG;
        __syncwarp();
        while (sink < 0) {
            SR |= (1u << i);
            const float ui = u[i];
            if (lane < T && !((SC >> lane) & 1u)) {
                float r = minVal + cost[i * T + lane] - ui - v[lane];
                if (r < spc[lane]) { spc[lane] = r; path[lane] = i; }
            }
            __syncwarp();
            float candv = (lane < T && !((SC >> lane) & 1u)) ? spc[lane]
                                                             : BIG;
            float m = candv;
            for (int off = 16; off; off >>= 1)
                m = fminf(m, __shfl_down_sync(FULL, m, off));
            m = __shfl_sync(FULL, m, 0);
            unsigned eq = __ballot_sync(FULL, candv == m);
            unsigned una = __ballot_sync(
                FULL, candv == m && lane < T && row4col[lane] < 0);
            int j = una ? (__ffs(una) - 1) : (__ffs(eq) - 1);
            minVal = m;
            SC |= (1u << j);
            if (row4col[j] < 0) sink = j;
            else i = row4col[j];
            __syncwarp();
        }
        if (lane == currow) u[lane] += minVal;
        if (lane < T && ((SR >> lane) & 1u) && lane != currow)
            u[lane] += minVal - spc[col4row[lane]];
        if (lane < T && ((SC >> lane) & 1u))
            v[lane] -= minVal - spc[lane];
        __syncwarp();
        if (lane == 0) {
            int j = sink;
            for (;;) {
                int ii = path[j];
                row4col[j] = ii;
                int tmp = col4row[ii];
                col4row[ii] = j;
                j = tmp;
                if (ii == currow) break;
            }
        }
        __syncwarp();
    }
    float mine = (lane < T) ? cost[lane * T + col4row[lane]] : 0.0f;
    double tot = (double)mine;
    for (int off = 16; off; off >>= 1)
        tot += __shfl_down_sync(FULL, tot, off);
    return __shfl_sync(FULL, tot, 0);
}

extern "C" {

// One block per candidate cell; the candidate cloud is staged to shared
// memory once and reused by every warp; warp w solves the assignment
// problems of focal cells w, w+warps, ... of the batch.
__global__ void wd_pair_kernel(
        const float* __restrict__ cand,   // [ncand, T, K] raw clouds
        const float* __restrict__ foc,    // [nfocal, T, K] pre-scaled
        const float* __restrict__ sw,     // [nfocal, K] 1/sd scales
        float* __restrict__ out,          // [nfocal, ncand] total costs
        const int ncand, const int nfocal) {
    extern __shared__ float shm[];
    const int warps = blockDim.x >> 5;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long c = blockIdx.x;
    if (c >= ncand) return;

    float* candS = shm;  // T*K
    float* base = shm + T * K + (long)w * WARP_FLOATS;
    float* cost = base;
    float* u = cost + T * T;
    float* v = u + T;
    float* spc = v + T;
    float* swS = spc + T;
    int* ints = (int*)(swS + K);
    int* path = ints;
    int* row4col = ints + T;
    int* col4row = ints + 2 * T;

    for (int idx = threadIdx.x; idx < T * K; idx += blockDim.x)
        candS[idx] = cand[c * (long)(T * K) + idx];
    __syncthreads();

    for (int f = w; f < nfocal; f += warps) {
        for (int idx = lane; idx < K; idx += 32)
            swS[idx] = sw[(long)f * K + idx];
        __syncwarp();
        float focReg[K];
        if (lane < T) {
            const float* src = foc + ((long)f * T + lane) * K;
            #pragma unroll
            for (int k = 0; k < K; ++k) focReg[k] = src[k];
        }
        if (lane < T) {
            for (int s = 0; s < T; ++s) {
                float acc = 0.0f;
                #pragma unroll
                for (int k = 0; k < K; ++k) {
                    float d = candS[s * K + k] * swS[k] - focReg[k];
                    acc = fmaf(d, d, acc);
                }
                cost[s * T + lane] = acc;
            }
        }
        __syncwarp();
        double tot = jv30(cost, u, v, spc, path, row4col, col4row);
        if (lane == 0) out[(long)f * ncand + c] = (float)tot;
        __syncwarp();
    }
}

// Batch of explicit cost matrices, one warp per problem (self-test only).
__global__ void lap_batch_kernel(const float* __restrict__ costs,
                                 double* __restrict__ totals,
                                 const int problems) {
    extern __shared__ float shm[];
    const int warps = blockDim.x >> 5;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    float* base = shm + (long)w * WARP_FLOATS;
    float* cost = base;
    float* u = cost + T * T;
    float* v = u + T;
    float* spc = v + T;
    float* swS = spc + T;
    int* ints = (int*)(swS + K);
    for (long p = blockIdx.x * warps + w; p < problems;
         p += (long)gridDim.x * warps) {
        for (int idx = lane; idx < T * T; idx += 32)
            cost[idx] = costs[p * (T * T) + idx];
        __syncwarp();
        double tot = jv30(cost, u, v, spc, ints, ints + T, ints + 2 * T);
        if (lane == 0) totals[p] = tot;
        __syncwarp();
    }
}

}  // extern "C"
"""

WARPS_PER_BLOCK = 16
WARP_FLOATS = T * T + 3 * T + K + 3 * T
SHARED_BYTES = 4 * (T * K + WARPS_PER_BLOCK * WARP_FLOATS)


def build_kernels():
    import cupy as cp

    module = cp.RawModule(code=KERNEL_SOURCE, options=("-std=c++17",))
    pair = module.get_function("wd_pair_kernel")
    lap = module.get_function("lap_batch_kernel")
    for kernel in (pair, lap):
        kernel.max_dynamic_shared_size_bytes = SHARED_BYTES
    return pair, lap


def self_test() -> int:
    import cupy as cp

    pair_kernel, lap_kernel = build_kernels()
    rng = np.random.default_rng(20260816)
    failures = 0

    print("self-test 1: JV solver vs scipy on explicit cost matrices")
    blocks = 64
    for label, costs in (
        ("uniform", rng.random((4096, T, T))),
        ("lognormal", rng.lognormal(0.0, 2.0, (4096, T, T))),
        ("quantized ties", np.round(rng.random((4096, T, T)) * 8.0) / 8.0),
        ("near-degenerate", np.repeat(rng.random((256, 1, T)), T, axis=1)
         + 1e-6 * rng.random((256, T, T))),
    ):
        costs32 = np.ascontiguousarray(costs, dtype=np.float32)
        d_costs = cp.asarray(costs32)
        d_totals = cp.zeros(len(costs32), dtype=cp.float64)
        lap_kernel((blocks,), (32 * WARPS_PER_BLOCK,),
                   (d_costs, d_totals, np.int32(len(costs32))),
                   shared_mem=SHARED_BYTES)
        gpu = cp.asnumpy(d_totals)
        ref = np.array([wd.lap_cost_total(matrix.astype(np.float64))
                        for matrix in costs32])
        scale = np.maximum(np.abs(ref), 1e-12)
        worst = np.max(np.abs(gpu - ref) / scale)
        status = "ok" if worst < 5e-6 else "FAIL"
        failures += status == "FAIL"
        print(f"  {label:>16}: n={len(costs32)}  max rel err {worst:.2e}  "
              f"{status}")

    print("self-test 2: pair kernel vs the scipy reference W2")
    n_cand, n_focal = 96, 40
    cand = rng.standard_normal((n_cand, T, K)).astype(np.float32)
    foc_raw = (rng.standard_normal((n_focal, T, K)) * 1.5 + 0.3)
    sd = np.maximum(foc_raw.std(axis=1, ddof=1), wd.SD_FLOOR)
    sw = (1.0 / sd).astype(np.float32)
    foc_scaled = (foc_raw / sd[:, None, :]).astype(np.float32)
    d_out = cp.zeros((n_focal, n_cand), dtype=cp.float32)
    pair_kernel((n_cand,), (32 * WARPS_PER_BLOCK,),
                (cp.asarray(cand), cp.asarray(foc_scaled), cp.asarray(sw),
                 d_out, np.int32(n_cand), np.int32(n_focal)),
                shared_mem=SHARED_BYTES)
    gpu_d = np.sqrt(cp.asnumpy(d_out) / T)
    worst = 0.0
    for f, c in zip(rng.integers(0, n_focal, 64),
                    rng.integers(0, n_cand, 64)):
        ref = wd.wasserstein2_equal_samples(cand[c], foc_raw[f], sd[f])
        worst = max(worst, abs(gpu_d[f, c] - ref) / max(ref, 1e-12))
    status = "ok" if worst < 1e-4 else "FAIL"
    failures += status == "FAIL"
    print(f"  64 sampled pairs: max rel err {worst:.2e}  {status}")

    print("self-test 3: identical clouds give zero distance")
    d_out = cp.zeros((1, 1), dtype=cp.float32)
    one = cand[:1]
    sd1 = np.maximum(one[0].std(axis=0, ddof=1), wd.SD_FLOOR)
    sw1 = (1.0 / sd1)[None, :].astype(np.float32)
    scaled = (one / sd1[None, None, :]).astype(np.float32)
    pair_kernel((1,), (32 * WARPS_PER_BLOCK,),
                (cp.asarray(one), cp.asarray(scaled), cp.asarray(sw1),
                 d_out, np.int32(1), np.int32(1)),
                shared_mem=SHARED_BYTES)
    zero = float(cp.asnumpy(d_out)[0, 0])
    status = "ok" if zero < 1e-8 else "FAIL"
    failures += status == "FAIL"
    print(f"  self distance {zero:.2e}  {status}")

    print("self-test", "PASSED" if not failures else "FAILED")
    return 1 if failures else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--resolution", type=float, default=0.5,
                        choices=(0.5, 1.0, 2.0))
    parser.add_argument("--scenarios", nargs="+", default=list(wd.SCENARIOS))
    parser.add_argument("--focal-batch", type=int, default=512)
    parser.add_argument("--audit-samples", type=int, default=512,
                        help="random winner pairs recomputed in float64 "
                             "with scipy")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def pack(yearly: np.ndarray, mask_yx: np.ndarray) -> np.ndarray:
    packed = yearly[:, :, mask_yx]
    return np.ascontiguousarray(np.moveaxis(packed, 2, 0), dtype=np.float32)


def eigenvalues_for_sigma(correlation: np.ndarray, mask_yx: np.ndarray,
                          chunk: int = 8192):
    matrices = np.moveaxis(correlation[:, :, mask_yx], 2, 0)
    lams = np.zeros((matrices.shape[0], K), dtype=np.float64)
    retained = np.zeros(matrices.shape[0], dtype=np.int16)
    for start in range(0, matrices.shape[0], chunk):
        block = np.asarray(matrices[start:start + chunk], dtype=np.float64)

        bad = ~np.isfinite(block).all(axis=(1, 2))
        block[bad] = np.eye(K)
        block = 0.5 * (block + np.swapaxes(block, 1, 2))
        values, counts = wd.sigma_eigenvalues(block)
        values[bad] = np.nan
        counts[bad] = 0
        lams[start:start + chunk] = values
        retained[start:start + chunk] = counts
    return lams, retained


def displacement_squared(mu_future: np.ndarray, mu_cand_at: np.ndarray,
                         sd_icv: np.ndarray) -> np.ndarray:
    z = (mu_future - mu_cand_at) / np.maximum(sd_icv, wd.SD_FLOOR)
    return np.sum(z * z, axis=-1)


def run_search(args: argparse.Namespace) -> int:
    import cupy as cp

    resolution = args.resolution
    t_start = time.time()
    out_dir = wd.product_directory(resolution)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [ssp for ssp in args.scenarios
            if args.overwrite
            or not (out_dir / f"analogues_{ssp}_2071.2100.nc").exists()]
    if not todo:
        print("all products exist; use --overwrite")
        return 0

    print(f"loading inputs at {resolution:.1f} deg", flush=True)
    lat, lon, land = wd.load_grid(resolution)
    hist_clouds = []
    for model in wd.MODELS:
        yearly = wd.load_model_yearly_features(resolution, model,
                                               "historical")
        land &= np.isfinite(yearly).all(axis=(0, 1))
        hist_clouds.append(yearly)
    ny, nx = land.shape
    n_cells = int(land.sum())
    flat_index = np.flatnonzero(land.ravel()).astype(np.int32)
    yy, xx = np.where(land)
    print(f"  candidate/focal cells: {n_cells}  grid {ny}x{nx}", flush=True)


    cands = np.stack([pack(yearly, land) for yearly in hist_clouds])
    del hist_clouds
    mu_cands = cands.mean(axis=2).astype(np.float64)
    mu_cand_consensus = mu_cands.mean(axis=0)

    variability = wd.load_variability(resolution, with_correlation=True)
    sd_icv = np.moveaxis(variability.standard_deviation[:, land], 1, 0)
    sd_icv = np.asarray(sd_icv, dtype=np.float64)
    lams, retained = eigenvalues_for_sigma(variability.correlation, land)
    del variability
    print(f"  sigma null ready (median retained eigenvalues "
          f"{int(np.median(retained[retained > 0]))})", flush=True)

    members = {model: wd.load_member(resolution, model)
               for model in wd.MODELS}

    pair_kernel, _ = build_kernels()
    d_cands = cp.asarray(cands)
    n_models = len(wd.MODELS)
    batch = args.focal_batch
    audit_rng = np.random.default_rng(97)
    audit_worst = 0.0
    audit_count = 0

    for ssp in todo:
        print(f"[{ssp}] loading future clouds", flush=True)
        futures = []
        for model in wd.MODELS:
            yearly = wd.load_model_yearly_features(resolution, model, ssp)
            packed = pack(yearly, land)
            if not np.isfinite(packed).all():
                raise SystemExit(
                    f"{model} {ssp}: non-finite values in the future "
                    "cloud over the land mask")
            futures.append(packed)
        futures = np.stack(futures)
        mu_future = futures.mean(axis=2).astype(np.float64)
        sd_future = np.maximum(futures.std(axis=2, ddof=1),
                               wd.SD_FLOOR)
        d_futures = cp.asarray(futures)
        d_sw = cp.asarray((1.0 / sd_future).astype(np.float32))

        best = {
            "mean_idx": np.zeros(n_cells, dtype=np.int32),
            "mean_val": np.zeros(n_cells, dtype=np.float32),
            "median_idx": np.zeros(n_cells, dtype=np.int32),
            "median_val": np.zeros(n_cells, dtype=np.float32),
            "model_at_win": np.zeros((n_models, n_cells), dtype=np.float32),
            "model_own_idx": np.zeros((n_models, n_cells), dtype=np.int32),
            "model_own_val": np.zeros((n_models, n_cells), dtype=np.float32),
            "top_idx": np.zeros((n_models, n_cells, TOP_K), dtype=np.int32),
            "top_val": np.zeros((n_models, n_cells, TOP_K),
                                dtype=np.float32),
        }

        pair_seconds = 0.0
        for start in range(0, n_cells, batch):
            stop = min(start + batch, n_cells)
            width = stop - start
            fields = cp.empty((n_models, width, n_cells), dtype=cp.float32)
            t0 = time.time()
            for m in range(n_models):
                sw_b = d_sw[m, start:stop]
                foc_scaled = (d_futures[m, start:stop]
                              * sw_b[:, None, :])
                foc_scaled = cp.ascontiguousarray(foc_scaled)
                pair_kernel((n_cells,), (32 * WARPS_PER_BLOCK,),
                            (d_cands[m], foc_scaled,
                             cp.ascontiguousarray(sw_b),
                             fields[m], np.int32(n_cells), np.int32(width)),
                            shared_mem=SHARED_BYTES)
            cp.cuda.runtime.deviceSynchronize()
            cp.sqrt(fields / np.float32(T), out=fields)
            pair_seconds += time.time() - t0

            mean_field = fields.mean(axis=0)
            median_field = cp.median(fields, axis=0)
            idx = cp.argmin(mean_field, axis=1)
            best["mean_idx"][start:stop] = cp.asnumpy(idx)
            rows = cp.arange(width)
            best["mean_val"][start:stop] = cp.asnumpy(
                mean_field[rows, idx])
            best["model_at_win"][:, start:stop] = cp.asnumpy(
                fields[:, rows, idx])
            midx = cp.argmin(median_field, axis=1)
            best["median_idx"][start:stop] = cp.asnumpy(midx)
            best["median_val"][start:stop] = cp.asnumpy(
                median_field[rows, midx])
            for m in range(n_models):
                oidx = cp.argmin(fields[m], axis=1)
                best["model_own_idx"][m, start:stop] = cp.asnumpy(oidx)
                best["model_own_val"][m, start:stop] = cp.asnumpy(
                    fields[m][rows, oidx])
                part = cp.argpartition(fields[m], TOP_K, axis=1)[:, :TOP_K]
                vals = cp.take_along_axis(fields[m], part, axis=1)
                order = cp.argsort(vals, axis=1)
                best["top_idx"][m, start:stop] = cp.asnumpy(
                    cp.take_along_axis(part, order, axis=1))
                best["top_val"][m, start:stop] = cp.asnumpy(
                    cp.take_along_axis(vals, order, axis=1))
            del fields, mean_field, median_field
            done = stop
            rate = done / max(pair_seconds, 1e-9)
            print(f"  [{ssp}] focal {done}/{n_cells} "
                  f"({rate:,.0f} cells/s kernel)", flush=True)


        for _ in range(max(args.audit_samples // len(todo), 128)):
            f = int(audit_rng.integers(0, n_cells))
            m = int(audit_rng.integers(0, n_models))
            c = int(best["model_own_idx"][m, f]
                    if audit_rng.random() < 0.5
                    else best["mean_idx"][f])
            ref = wd.wasserstein2_equal_samples(
                cands[m, c].astype(np.float64),
                futures[m, f].astype(np.float64), sd_future[m, f])
            gpu_val = None
            if c == best["model_own_idx"][m, f]:
                gpu_val = float(best["model_own_val"][m, f])
            if c == best["mean_idx"][f]:
                gpu_val = float(best["model_at_win"][m, f])
            if gpu_val is not None and ref > 1e-9:
                audit_worst = max(audit_worst,
                                  abs(gpu_val - ref) / ref)
                audit_count += 1


        mu_consensus = mu_future.mean(axis=0)
        win = best["mean_idx"]
        d2_ens = displacement_squared(mu_consensus,
                                      mu_cand_consensus[win], sd_icv)
        d_models = np.sqrt(np.stack([
            displacement_squared(mu_future[m], mu_cands[m][win], sd_icv)
            for m in range(n_models)]))
        d2_model_mean = d_models.mean(axis=0) ** 2
        x_values = np.concatenate(
            [d2_ens[:, None], d2_model_mean[:, None],
             (d_models ** 2).T], axis=1)
        print(f"  [{ssp}] sigma: generalized chi-square at winners",
              flush=True)
        survival = wd.generalized_chi2_survival(lams, x_values)
        sigmas = wd.sigma_from_survival(survival)
        sigma_ens = sigmas[:, 0]
        sigma_model_mean = sigmas[:, 1]
        sigma_models = sigmas[:, 2:].T

        write_product(
            out_dir, ssp, resolution, lat, lon, land, flat_index, yy, xx,
            best, np.sqrt(d2_ens), sigma_ens, sigma_model_mean,
            sigma_models, retained, members,
            n_cells, audit_worst, audit_count)
        del d_futures, d_sw, futures

    print(f"done in {(time.time() - t_start) / 60.0:.1f} min "
          f"(float64 audit: {audit_count} pairs, "
          f"max rel dev {audit_worst:.2e})", flush=True)
    return 0


def write_product(out_dir, ssp, resolution, lat, lon, land, flat_index,
                  yy, xx, best, ens_displacement, sigma_ens,
                  sigma_model_mean, sigma_models, retained, members,
                  n_cells, audit_worst, audit_count) -> None:
    import netCDF4

    ny, nx = land.shape

    def grid(values, fill=np.nan, dtype=np.float32):
        field = np.full((ny, nx), fill, dtype=dtype)
        field[land] = values
        return field

    path = out_dir / f"analogues_{ssp}_2071.2100.nc"
    temporary = path.with_name(f".{path.name}.tmp")
    with netCDF4.Dataset(temporary, "w") as out:
        out.createDimension("lat", ny)
        out.createDimension("lon", nx)
        out.createDimension("model", len(wd.MODELS))

        def var(name, dtype, dims, values, **attrs):
            kwargs = {"zlib": True, "complevel": 4}
            if dtype in ("f4", "f8"):
                kwargs["fill_value"] = np.nan
            handle = out.createVariable(name, dtype, dims, **kwargs)
            handle[:] = values
            for key, value in attrs.items():
                handle.setncattr(key, value)

        var("lat", "f8", ("lat",), lat, units="degrees_north")
        var("lon", "f8", ("lon",), lon, units="degrees_east")
        model_var = out.createVariable("model", str, ("model",))
        member_var = out.createVariable("model_member", str, ("model",))
        for index, model in enumerate(wd.MODELS):
            model_var[index] = model
            member_var[index] = members[model]

        win = best["mean_idx"]
        var("wasserstein_distance", "f4", ("lat", "lon"),
            grid(best["mean_val"]),
            long_name=("minimum model-averaged quadratic Wasserstein "
                       "distance (the analogue-selection metric)"))
        var("ensemble_distance", "f4", ("lat", "lon"),
            grid(ens_displacement),
            long_name=("ICV-standardized consensus mean displacement "
                       "at the selected analogue (the sigma input; not a "
                       "Wasserstein value)"))
        var("sigma_dissimilarity", "f4", ("lat", "lon"), grid(sigma_ens),
            units="sigma",
            long_name=("sigma dissimilarity of ensemble_distance under "
                       "the generalized chi-square null of the focal "
                       "pooled-historical correlation eigenvalues"))
        var("sigma_dissimilarity_model_mean", "f4", ("lat", "lon"),
            grid(sigma_model_mean), units="sigma",
            long_name=("sigma of the model-averaged ICV-standardized "
                       "displacement; includes inter-model spread, so it "
                       "upper-bounds sigma_dissimilarity"))
        var("analogue_lat", "f8", ("lat", "lon"), grid(lat[yy[win]]),
            units="degrees_north")
        var("analogue_lon", "f8", ("lat", "lon"), grid(lon[xx[win]]),
            units="degrees_east")
        var("analogue_lat_index", "i4", ("lat", "lon"),
            grid(yy[win], fill=-1, dtype=np.int32))
        var("analogue_lon_index", "i4", ("lat", "lon"),
            grid(xx[win], fill=-1, dtype=np.int32))
        var("analogue_flat_index", "i4", ("lat", "lon"),
            grid(flat_index[win], fill=-1, dtype=np.int32))
        var("retained_component_count", "i2", ("lat", "lon"),
            grid(retained, fill=0, dtype=np.int16),
            long_name=("correlation eigenvalues above 0.001 used by the "
                       "generalized chi-square sigma null"))
        var("median_distance", "f4", ("lat", "lon"),
            grid(best["median_val"]),
            long_name=("minimum model-median Wasserstein distance "
                       "(Bulut et al. robustness check)"))
        var("median_analogue_flat_index", "i4", ("lat", "lon"),
            grid(flat_index[best["median_idx"]], fill=-1, dtype=np.int32))

        model_grid = np.full((len(wd.MODELS), ny, nx), np.nan,
                             dtype=np.float32)
        for m in range(len(wd.MODELS)):
            model_grid[m][land] = best["model_at_win"][m]
        var("model_distance", "f4", ("model", "lat", "lon"), model_grid,
            long_name="per-model Wasserstein distance at the selected "
                      "analogue")
        for m in range(len(wd.MODELS)):
            model_grid[m] = np.nan
            model_grid[m][land] = sigma_models[m]
        var("model_sigma", "f4", ("model", "lat", "lon"), model_grid,
            units="sigma",
            long_name=("per-model sigma dissimilarity (ICV-standardized "
                       "per-model mean displacement at the selected "
                       "analogue); the across-model spread is the "
                       "inter-model uncertainty of the novelty estimate"))
        for m in range(len(wd.MODELS)):
            model_grid[m] = np.nan
            model_grid[m][land] = best["model_own_val"][m]
        var("model_min_distance", "f4", ("model", "lat", "lon"), model_grid,
            long_name="each model's own minimum Wasserstein distance")
        model_idx = np.full((len(wd.MODELS), ny, nx), -1, dtype=np.int32)
        for m in range(len(wd.MODELS)):
            model_idx[m][land] = flat_index[best["model_own_idx"][m]]
        var("model_analogue_flat_index", "i4", ("model", "lat", "lon"),
            model_idx,
            long_name="each model's own best-analogue flat index")

        out.setncattr("title",
                      "Model-averaged closest Wasserstein climate analogues")
        out.setncattr("scenario", ssp)
        out.setncattr("period", "2071.2100")
        out.setncattr("historical_period", "1985.2014")
        out.setncattr("resolution_deg", f"{resolution:.1f}")
        out.setncattr("ensemble_models", ", ".join(wd.MODELS))
        out.setncattr("ensemble_members",
                      ", ".join(members[m] for m in wd.MODELS))
        out.setncattr("ensemble_model_count", np.int16(len(wd.MODELS)))
        out.setncattr("climate_vector", ", ".join(wd.feature_names()))
        out.setncattr(
            "distance_definition",
            "D_m(j,i) = W2(A'_mi, B'_mj): exact quadratic Wasserstein "
            "distance between 30-year yearly feature clouds, both "
            "standardized by the focal future sample SD per feature "
            "(Bulut et al. 2025 rule); A_mi = model m's own ISIMIP3b "
            "bias-adjusted historical 1985-2014, B_mj = the same model's "
            "SSP 2071-2100 (stage i3); "
            "wasserstein_distance = min_i mean_m D_m(j,i)")
        out.setncattr(
            "analogue_selection",
            "argmin over candidates of the model-averaged Wasserstein "
            "distance; per-model distance fields are computed first and "
            "averaged cell-wise (model variables are never averaged "
            "before the distance)")
        out.setncattr(
            "novelty_definition",
            "sigma_dissimilarity = Phi^-1((1 + F(ensemble_distance^2))/2) "
            "with F the generalized chi-square CDF sum_k lambda_k chi2_1 "
            "over the eigenvalues (> 0.001) of the focal correlation "
            "matrix (SD and correlation of the pooled detrended "
            "historical 1985-2014 yearly features of the four "
            "bias-adjusted models; see the variability file); "
            "ensemble_distance is the ICV-standardized consensus mean "
            "displacement at the selected analogue. The Wasserstein value "
            "itself is not sigma-converted: an empirical 30-sample W2 has "
            "a positive sampling floor even for identical distributions.")
        out.setncattr("bias_adjustment",
                      "ISIMIP3BASD v2.5 onto W5E5, applied upstream by "
                      "ISIMIP; " + wd.LANGE_REFERENCE)
        out.setncattr("candidate_pool",
                      "each model's own bias-adjusted historical "
                      "1985-2014 yearly feature cloud; cells of the "
                      "ISIMIP no-Antarctica land mask north of 60S with "
                      "complete finite clouds in all four models")
        out.setncattr("candidate_count", np.int32(n_cells))
        out.setncattr("tie_rule", "lowest packed candidate index")
        out.setncattr(
            "compute_backend",
            "CuPy + custom CUDA kernel: exact exhaustive all-pair search; "
            "one warp per 30x30 Jonker-Volgenant assignment problem in "
            "shared memory, validated against "
            "scipy.optimize.linear_sum_assignment (--self-test)")
        out.setncattr(
            "numerical_precision",
            "float32 clouds, cost matrices and duals; float64 assignment "
            f"totals; float64 scipy audit of {audit_count} winner pairs: "
            f"max relative deviation {audit_worst:.3e}")
        out.setncattr("method_reference", wd.WD_REFERENCE)
        out.setncattr("w5e5_reference", wd.W5E5_REFERENCE)
        out.setncattr("search_complete", np.int8(1))
        out.setncattr("history",
                      time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                      + " created by Climate_WD/analogues/"
                        "w1_wasserstein_analogues.py")
    temporary.replace(path)
    print(f"  wrote {path}", flush=True)

    top_path = out_dir / f"analogues_{ssp}_2071.2100_top{TOP_K}.nc"
    temporary = top_path.with_name(f".{top_path.name}.tmp")
    with netCDF4.Dataset(temporary, "w") as out:
        out.createDimension("lat", ny)
        out.createDimension("lon", nx)
        out.createDimension("model", len(wd.MODELS))
        out.createDimension("rank", TOP_K)
        out.createVariable("lat", "f8", ("lat",))[:] = lat
        out.createVariable("lon", "f8", ("lon",))[:] = lon
        model_var = out.createVariable("model", str, ("model",))
        for index, model in enumerate(wd.MODELS):
            model_var[index] = model
        idx_var = out.createVariable("top_flat_index", "i4",
                                     ("model", "rank", "lat", "lon"),
                                     zlib=True, complevel=4)
        val_var = out.createVariable("top_distance", "f4",
                                     ("model", "rank", "lat", "lon"),
                                     zlib=True, complevel=4,
                                     fill_value=np.nan)
        idx_field = np.full((len(wd.MODELS), TOP_K, ny, nx), -1,
                            dtype=np.int32)
        val_field = np.full((len(wd.MODELS), TOP_K, ny, nx), np.nan,
                            dtype=np.float32)
        for m in range(len(wd.MODELS)):
            idx_field[m, :, land] = flat_index[best["top_idx"][m]].T.reshape(
                TOP_K, -1).T
            val_field[m, :, land] = best["top_val"][m]
        idx_var[:] = idx_field
        val_var[:] = val_field
        out.setncattr("scenario", ssp)
        out.setncattr("content",
                      f"each model's {TOP_K} lowest-distance candidate "
                      "cells per focal cell (Bulut et al. 2025 agreement "
                      "diagnostic)")
        out.setncattr("method_reference", wd.WD_REFERENCE)
    temporary.replace(top_path)
    print(f"  wrote {top_path}", flush=True)


def main() -> int:
    args = parse_args()
    if args.self_test:
        return self_test()
    return run_search(args)


if __name__ == "__main__":
    raise SystemExit(main())
