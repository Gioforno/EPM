#define EPM_IMPLEMENTATION
#include "external/epm.hpp"

#include <cstdio>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <cmath>
#include <cuda_runtime.h>

void computeKey(
    const Particle* ps,
    int width, 
    int height, 
    int z,
    int n,
    int* keys, 
    int* idx,
    int dimCell
    ) 
     {
    
    for(int i=0; i<n;i++) {
        Particle p = ps[i];

        int cx = min(max((int)floor(p.x/dimCell), 0), width - 1);
        int cy = min(max((int)floor(p.y/dimCell),0), height - 1);

        keys[i] = cy * width + cx;
        idx[i] = i;
    }
    
}
void sortKeys(
    int* keys,
    int* idx, 
    int numCell, 
    int* cellStart, 
    int* sortIdx,
    int n
) 
    {
    int count[numCell+1];
    memset(count, 0, sizeof(count));

    for(int i=0;i<n;++i){
        count[keys[i]+1]++;
    }
    for(int j = 0; j<numCell; ++j){
        count[j+1] = count[j] + count[j+1];
    }

    memcpy(cellStart, count, (numCell + 1)*sizeof(int));

    for (int i = 0; i < n; ++i) {
        sortIdx[count[keys[i]]++] = i;
    }  
}

void reorderParticle(Particle* o_ps, const Particle* ps, int* idx,int n) {
    for(int i=0; i<n; i++) {
        o_ps[i] = ps[idx[i]];
    }
}

__global__ 
void kernelMult(float* d_pmap, int width, int height, int z, Particle* d_ps, int n, int dimX, int dimY, int cutoff, int* cellStart) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

//computation of the potential
    if (row < height && col < width) {

        float result = 0.0f;

        int cx = min(max((int)floorf(col / cutoff), 0), dimX - 1);
        int cy = min(max((int)floorf(row / cutoff), 0), dimY - 1);

        int rc2 = cutoff*cutoff;

        for(int ny=max(cy-1, 0); ny<min(cy+1, dimY-1); ny++) {
            int s = cellStart[ny*dimX + max(cx-1, 0)];
            int f = cellStart[ny*dimX + min(cx+1, dimX-1) + 1];

            for (int j=s;j<f;j++) {
                
                float dx = (float)col - d_ps[j].x;
                float dy = (float)row - d_ps[j].y;
                float dz = (float)z - d_ps[j].z;
                float d2 = dx*dx + dy*dy + dz*dz;
                if(d2 > rc2 || rc2 == 0) {
                    continue;
                }
                float d = sqrtf(d);

                result += d_ps[j].q / d;
            }
        }
        d_pmap[width * row + col] = result;

    }
}

float gpuC_calculate_z_slice(
    float* pmap,        // The potential map slice (width x height) 
    const int width,    // Width of the slice
    const int height,   // Height of the slice
    const int z,        // What z slice we are calculating
    const Particle* ps, // Particles of the system
    const int n         // Number of particles
    )        
{
    cudaEvent_t start, stop;
    int cutoff = 3;   //range of the cutoff
    int keys[n];
    int idx[n];
    int sortIdx[n];

    int dimX = (width  +cutoff - 1) /cutoff;      
    int dimY = (height +cutoff - 1) /cutoff;
    int numCells = dimX*dimY;
    int cellStart[numCells+1];
    Particle* o_ps = new Particle[n];

    auto startC = std::chrono::high_resolution_clock::now();

    computeKey(ps,dimX,dimY,z,n,keys,idx,cutoff);

    sortKeys(keys, idx, numCells, cellStart, sortIdx,n);

    reorderParticle(o_ps,ps,idx,n);

    auto stopC = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stopC - startC);

    //mem device allocation
    Particle* od_ps;   
    cudaMalloc(&od_ps, n*sizeof(Particle));
    cudaMemcpy(od_ps, o_ps, n*sizeof(Particle), cudaMemcpyHostToDevice);


    int* d_cellStart;
    cudaMalloc(&d_cellStart, (numCells+1)*sizeof(int));
    cudaMemcpy(d_cellStart, cellStart, (numCells+1)*sizeof(int), cudaMemcpyHostToDevice);


    float* d_pmap;   
    cudaMalloc(&d_pmap, (width*height) * sizeof(float));



//kernel initialization
    dim3 DimBlock(16, 16);
    dim3 DimGrid((width  + DimBlock.x - 1) / DimBlock.x,
                (height + DimBlock.y - 1) / DimBlock.y);

//device execution
    std::cout<<"Starting GPU cutoff computation"<<std::endl;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    kernelMult<<<DimGrid,DimBlock>>>(d_pmap,width,height,z,od_ps,n,dimX, dimY, cutoff,cellStart);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    

    float time = 0;
    cudaEventElapsedTime(&time, start, stop);

//retrive data to the host
    cudaMemcpy(pmap, d_pmap, (width*height) * sizeof(float), cudaMemcpyDeviceToHost);

//deallocation device memory
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_pmap);
    cudaFree(od_ps);
    cudaFree(cellStart);
    delete[] o_ps;

    return duration.count()+time;

}