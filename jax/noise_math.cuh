#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <string>
#include <vector>
__device__ const float2* g_official_gradient_table;
static __device__ inline float2 official_gradient_unit(float unit) {
    return g_official_gradient_table[(uint32_t)(unit*8388608.f)];
}
static void official_upload_gradients() {
    static float2* device=nullptr;
    if(!device) {
        char exe[4096];ssize_t n=readlink("/proc/self/exe",exe,sizeof(exe)-1);
        if(n<0){perror("readlink executable");exit(1);}exe[n]=0;
        std::string path(exe);path=path.substr(0,path.find_last_of('/'))+"/gradient_table.bin";
        FILE* f=fopen(path.c_str(),"rb");if(!f){perror(path.c_str());exit(1);}
        std::vector<float2> table(1<<23);
        if(fread(table.data(),sizeof(float2),table.size(),f)!=table.size()||fgetc(f)!=EOF) {
            fprintf(stderr,"Invalid official gradient lookup size\n");exit(1);
        }
        fclose(f);cudaError_t e=cudaMalloc(&device,table.size()*sizeof(float2));
        if(e==cudaSuccess)e=cudaMemcpy(device,table.data(),table.size()*sizeof(float2),cudaMemcpyHostToDevice);
        if(e!=cudaSuccess){fprintf(stderr,"Gradient upload: %s\n",cudaGetErrorString(e));exit(1);}
    }
    cudaError_t e=cudaMemcpyToSymbol(g_official_gradient_table,&device,sizeof(device));
    if(e!=cudaSuccess){fprintf(stderr,"Gradient pointer: %s\n",cudaGetErrorString(e));exit(1);}
}
static __device__ inline float official_noise_fade(float t) {
    return (t*t*t)*fmaf(t,fmaf(t,6.f,-15.f),10.f);
}
// Inner interpolation, before sqrt(2). Keep it so normalization can use the
// same FMA as CPU XLA's output fusion instead of subtracting from a rounded
// sqrt(2)*inner temporary. The min/max pass *does* round that multiplication.
static __device__ inline float official_noise_inner(float x,float y,
    float ax,float ay,float bx,float by,float cx,float cy,float dx,float dy) {
    float a=fmaf(y,ay,x*ax),b=fmaf(y,by,(x-1.f)*bx);
    float c=fmaf(y-1.f,cy,x*cx),d=fmaf(y-1.f,dy,(x-1.f)*dx);
    float tx=official_noise_fade(x),ty=official_noise_fade(y);
    float n0=fmaf(tx,b,a*(1.f-tx)),n1=fmaf(tx,d,c*(1.f-tx));
    return fmaf(1.f-ty,n0,ty*n1);
}
