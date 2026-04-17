// 7analogue.cu
// nvcc -O3 -std=c++17 7analogue.cu -lnetcdf -lnetcdf_c++4 -lcudart -o 7analogue.out

#include <netcdf>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <cuda_runtime.h>

using namespace netCDF;
using namespace netCDF::exceptions;

constexpr int NMONTH = 12;
// CUDA kernel 
__global__ void find_analogues_kernel(const float* hist1,
                                      const float* hist2,
                                      const float* hist3,
                                      const float* fut1,
                                      const float* fut2,
                                      const float* fut3,
                                      const float* std1,
                                      const float* std2,
                                      const float* std3,
                                      const float* lat_arr,
                                      const float* lon_arr,
                                      int nlat,
                                      int nlon,
                                      int nmonth,
                                      float* diss,
                                      float* res_lat,
                                      float* res_lon) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cells = nlat * nlon;
    if (idx >= cells) return;
    // skip NaNs, compute multivariate standardized distance
    bool nan_fut = false;
    for (int m = 0; m < nmonth; ++m) {
        if (isnan(fut1[m*cells + idx]) || isnan(fut2[m*cells + idx]) || isnan(fut3[m*cells + idx])) {
            nan_fut = true; break;
        }
    }
    if (nan_fut) {
        diss[idx] = NAN; res_lat[idx] = NAN; res_lon[idx] = NAN;
        return;
    }
    float best = INFINITY;
    int best_k = -1;
    for (int k = 0; k < cells; ++k) {
        float sum = 0.f;
        int cnt = 0;
        bool skip_h = false;
        for (int m = 0; m < nmonth; ++m) {
            float h1 = hist1[m*cells + k];
            if (isnan(h1)) { skip_h = true; break; }
            float sd1 = std1[m*cells + idx];
            if (sd1 > 0.f && !isnan(sd1)) {
                float d = (fut1[m*cells + idx] - h1)/sd1;
                sum += d*d; ++cnt;
            }
        }
        if (skip_h) continue;
        for (int m = 0; m < nmonth; ++m) {
            float h2 = hist2[m*cells + k];
            if (isnan(h2)) { skip_h = true; break; }
            float sd2 = std2[m*cells + idx];
            if (sd2 > 0.f && !isnan(sd2)) {
                float d = (fut2[m*cells + idx] - h2)/sd2;
                sum += d*d; ++cnt;
            }
        }
        if (skip_h) continue;
        for (int m = 0; m < nmonth; ++m) {
            float h3 = hist3[m*cells + k];
            if (isnan(h3)) { skip_h = true; break; }
            float sd3 = std3[m*cells + idx];
            if (sd3 > 0.f && !isnan(sd3)) {
                float d = (fut3[m*cells + idx] - h3)/sd3;
                sum += d*d; ++cnt;
            }
        }
        if (skip_h || cnt == 0) continue;
        float dist = sqrtf(sum);
        if (dist < best) { best = dist; best_k = k; }
    }
    if (best_k < 0) {
        diss[idx] = NAN; res_lat[idx] = NAN; res_lon[idx] = NAN;
    } else {
        diss[idx] = best;
        int r = best_k / nlon;
        int c = best_k % nlon;
        res_lat[idx] = lat_arr[r];
        res_lon[idx] = lon_arr[c];
    }
}

// Utility functions read_year, orient, write_nc 
std::vector<float> read_year(const std::string& path, const std::string& var,
                             size_t& nlat, size_t& nlon) {
    NcFile f(path, NcFile::read);
    NcVar v = f.getVar(var);
    auto dims = v.getDims();
    size_t nt = dims[0].getSize(); if (nt < NMONTH) throw std::runtime_error("Not enough time");
    nlat = dims[1].getSize(); nlon = dims[2].getSize(); size_t cells = nlat*nlon;
    std::vector<size_t> start{0,0,0}, count{NMONTH,nlat,nlon};
    std::vector<float> buf(NMONTH*cells);
    v.getVar(start,count,buf.data());
    return buf;
}

void orient(std::vector<float>& lat, std::vector<float>& lon,
            std::vector<float>& dat, size_t nlat, size_t nlon) {
    size_t cells=nlat*nlon;
    if(lat.front()>lat.back()){
        std::reverse(lat.begin(),lat.end());
        for(int m=0;m<NMONTH;++m){ float* ptr=dat.data()+m*cells;
            for(size_t i=0;i<nlat/2;++i) for(size_t j=0;j<nlon;++j)
                std::swap(ptr[i*nlon+j], ptr[(nlat-1-i)*nlon+j]);
        }
    }
    if(lon.back()>180.f){
        for(auto&L:lon) if(L>=180.f)L-=360.f;
        size_t half=nlon/2;
        std::rotate(lon.begin(),lon.begin()+half,lon.end());
        for(int m=0;m<NMONTH;++m){ float* ptr=dat.data()+m*cells;
            for(size_t i=0;i<nlat;++i)
                std::rotate(ptr+i*nlon, ptr+i*nlon+half, ptr+i*nlon+nlon);
        }
    }
}

void write_nc(const std::string& path, const std::vector<float>& lat,
              const std::vector<float>& lon, const std::vector<float>& diss,
              const std::vector<float>& rlat, const std::vector<float>& rlon,
              size_t nlat, size_t nlon) {
    NcFile nc(path, NcFile::replace);
    NcDim dlat=nc.addDim("lat",nlat), dlon=nc.addDim("lon",nlon);
    nc.addVar("lat",ncFloat,{dlat}).putVar(lat.data());
    nc.addVar("lon",ncFloat,{dlon}).putVar(lon.data());
    nc.addVar("dissimilarity",ncFloat,{dlat,dlon}).putVar(diss.data());
    nc.addVar("result_lat",ncFloat,{dlat,dlon}).putVar(rlat.data());
    nc.addVar("result_lon",ncFloat,{dlat,dlon}).putVar(rlon.data());
}

int main(){
    std::vector<std::string> scenarios={"ssp126","ssp245","ssp585"};
    std::vector<std::string> periods={"2041.2070","2071.2100"};
//    const std::string HIST_FILE="data/mean/ERA5_mean_1995.2024.nc";
//    const std::string STD_FILE ="data/ensemble/std.nc";
    const std::string HIST_FILE="data/regridded_0.5deg/ERA5_mean_1995.2024_0.5deg.nc";
    const std::string STD_FILE ="data/regridded_0.5deg/std_0.5deg.nc";
    const std::string VAR1="tasmax", VAR2="tasmin", VAR3="pr";
    const std::string STD1="tasmax_std",STD2="tasmin_std",STD3="pr_std";

    size_t nlat_h,nlon_h;
    auto hist1=read_year(HIST_FILE,VAR1,nlat_h,nlon_h);
    auto hist2=read_year(HIST_FILE,VAR2,nlat_h,nlon_h);
    auto hist3=read_year(HIST_FILE,VAR3,nlat_h,nlon_h);
    std::vector<float> lat(nlat_h), lon(nlon_h);
    { NcFile f(HIST_FILE,NcFile::read); f.getVar("lat").getVar(lat.data()); f.getVar("lon").getVar(lon.data()); }
    orient(lat,lon,hist1,nlat_h,nlon_h);
    orient(lat,lon,hist2,nlat_h,nlon_h);
    orient(lat,lon,hist3,nlat_h,nlon_h);

    size_t nlat_s,nlon_s;
    auto std1=read_year(STD_FILE,STD1,nlat_s,nlon_s);
    auto std2=read_year(STD_FILE,STD2,nlat_s,nlon_s);
    auto std3=read_year(STD_FILE,STD3,nlat_s,nlon_s);
    orient(lat,lon,std1,nlat_s,nlon_s);
    orient(lat,lon,std2,nlat_s,nlon_s);
    orient(lat,lon,std3,nlat_s,nlon_s);

    if(nlat_h!=nlat_s || nlon_h!=nlon_s){ std::cerr<<"Dimension mismatch"; return 1; }
    int nlat=int(nlat_h), nlon=int(nlon_h), nmonth=NMONTH;
    int cells=nlat*nlon;

    // Device alloc hist/std
    float *h1_d,*h2_d,*h3_d,*s1_d,*s2_d,*s3_d,*lat_d,*lon_d;
    cudaMalloc(&h1_d,cells*nmonth*sizeof(float)); cudaMalloc(&h2_d,cells*nmonth*sizeof(float)); cudaMalloc(&h3_d,cells*nmonth*sizeof(float));
    cudaMalloc(&s1_d,cells*nmonth*sizeof(float)); cudaMalloc(&s2_d,cells*nmonth*sizeof(float)); cudaMalloc(&s3_d,cells*nmonth*sizeof(float));
    cudaMalloc(&lat_d,nlat*sizeof(float)); cudaMalloc(&lon_d,nlon*sizeof(float));
    cudaMemcpy(h1_d,hist1.data(),cells*nmonth*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(h2_d,hist2.data(),cells*nmonth*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(h3_d,hist3.data(),cells*nmonth*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(s1_d,std1.data(), cells*nmonth*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(s2_d,std2.data(), cells*nmonth*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(s3_d,std3.data(), cells*nmonth*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(lat_d,lat.data(),  nlat*sizeof(float),      cudaMemcpyHostToDevice);
    cudaMemcpy(lon_d,lon.data(),  nlon*sizeof(float),      cudaMemcpyHostToDevice);

    // Loop scenarios/periods
    for(auto &sc:scenarios){
      for(auto &pd:periods){
//        std::string fut_file = "data/ensemble/ensemble_"+sc+"_"+pd+".nc";
//        std::string out_file = "data/analogues/analogues_"+sc+"_"+pd+".nc";
        std::string fut_file = "data/regridded_0.5deg/ensemble_"+sc+"_"+pd+"_0.5deg.nc";
        std::string out_file = "data/regridded_0.5deg/analogues_"+sc+"_"+pd+".nc";
        size_t nlat_f,nlon_f;
        auto fut1=read_year(fut_file,VAR1,nlat_f,nlon_f);
        auto fut2=read_year(fut_file,VAR2,nlat_f,nlon_f);
        auto fut3=read_year(fut_file,VAR3,nlat_f,nlon_f);
        orient(lat,lon,fut1,nlat_f,nlon_f);
        orient(lat,lon,fut2,nlat_f,nlon_f);
        orient(lat,lon,fut3,nlat_f,nlon_f);

        // Device alloc fut & result
        float *f1_d,*f2_d,*f3_d,*diss_d,*rla_d,*rlo_d;
        cudaMalloc(&f1_d,cells*nmonth*sizeof(float)); cudaMalloc(&f2_d,cells*nmonth*sizeof(float)); cudaMalloc(&f3_d,cells*nmonth*sizeof(float));
        cudaMalloc(&diss_d,cells*sizeof(float)); cudaMalloc(&rla_d,cells*sizeof(float)); cudaMalloc(&rlo_d,cells*sizeof(float));
        cudaMemcpy(f1_d,fut1.data(),cells*nmonth*sizeof(float),cudaMemcpyHostToDevice);
        cudaMemcpy(f2_d,fut2.data(),cells*nmonth*sizeof(float),cudaMemcpyHostToDevice);
        cudaMemcpy(f3_d,fut3.data(),cells*nmonth*sizeof(float),cudaMemcpyHostToDevice);

        // Launch kernel
        int block=256, grid=(cells+block-1)/block;
        find_analogues_kernel<<<grid,block>>>(
          h1_d,h2_d,h3_d, f1_d,f2_d,f3_d, s1_d,s2_d,s3_d, lat_d,lon_d,
          nlat,nlon,nmonth, diss_d,rla_d,rlo_d);
        cudaDeviceSynchronize();

        // Copy back & free fut
        std::vector<float> diss(cells), rlat(cells), rlon(cells);
        cudaMemcpy(diss.data(),diss_d,cells*sizeof(float),cudaMemcpyDeviceToHost);
        cudaMemcpy(rlat.data(),rla_d,cells*sizeof(float),cudaMemcpyDeviceToHost);
        cudaMemcpy(rlon.data(),rlo_d,cells*sizeof(float),cudaMemcpyDeviceToHost);
        cudaFree(f1_d); cudaFree(f2_d); cudaFree(f3_d);
        cudaFree(diss_d); cudaFree(rla_d); cudaFree(rlo_d);

        // Write
        write_nc(out_file,lat,lon,diss,rlat,rlon,nlat_h,nlon_h);
        std::cout<<"[OK] "<<out_file<<" written\n";
      }
    }

    // Free hist & std & coords
    cudaFree(h1_d); cudaFree(h2_d); cudaFree(h3_d);
    cudaFree(s1_d); cudaFree(s2_d); cudaFree(s3_d);
    cudaFree(lat_d); cudaFree(lon_d);
    return 0;
}
