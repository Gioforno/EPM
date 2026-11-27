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
        int cz = min(max((int)floor(p.z/dimCell),0), z - 1);

        keys[i] = (cz * height + cy) * width + cx;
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
void kernelMult(
    float* d_pmap, 
    int width, 
    int height, 
    int z, 
    Particle* d_ps, 
    int dimX, 
    int dimY, 
    int dimZ,
    int cutoff, 
    int* cellStart
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int seen = 0, kept = 0;
//computation of the potential
    if (row < height && col < width) {

        float result = 0.0f;

        int cx = min(max((int)floorf(col / cutoff), 0), dimX - 1);
        int cy = min(max((int)floorf(row / cutoff), 0), dimY - 1);
        int cz = min(max((int)floorf(z / cutoff), 0), dimZ - 1);

        int rc2 = cutoff*cutoff;
        
        for (int nz=max(cz-1, 0); nz<=min(cz+1, dimZ-1); nz++) {
            for(int ny=max(cy-1, 0); ny<=min(cy+1, dimY-1); ny++) {
                int s = cellStart[(nz * dimY + ny) * dimX + max(cx-1, 0)];
                int f = cellStart[(nz * dimY + ny) * dimX + min(cx+1, dimX-1) + 1];
                
                for (int j=s;j<f;j++) {
                    seen++;
                    float dx = (float)col - d_ps[j].x;
                    float dy = (float)row - d_ps[j].y;
                    float dz = (float)z - d_ps[j].z;
                    float d2 = dx*dx + dy*dy + dz*dz;
                    if(d2 > rc2 || d2 == 0.0f) {
                        continue;
                    }
                    kept++;
                    float d = sqrtf(d2);

                    result += d_ps[j].q / d;
                   
                }
                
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
    int cutoff = 35;   //range of the cutoff can be increase a little, not over 50
    int keys[n];
    int idx[n];
    int sortIdx[n];

    int dimX = (width  + cutoff - 1) /cutoff;      
    int dimY = (height + cutoff - 1) /cutoff;
    int dimZ = (height + cutoff - 1) /cutoff; //max z is the same as max y
    int numCells = dimX*dimY*dimZ;
    int cellStart[numCells+1];
    Particle* o_ps = new Particle[n];

    auto startC = std::chrono::high_resolution_clock::now();

    computeKey(ps,dimX,dimY,dimZ,n,keys,idx,cutoff);

    sortKeys(keys, idx, numCells, cellStart, sortIdx,n);

    reorderParticle(o_ps,ps,sortIdx,n);

    auto stopC = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stopC - startC);

    //mem device allocation
    Particle* od_ps;   
    cudaMalloc(&od_ps, n*sizeof(Particle));
    cudaMemcpy(od_ps, o_ps, n*sizeof(Particle), cudaMemcpyHostToDevice);

    if(cellStart[numCells] == n) {
        printf("ok");
    }
    int* d_cellStart;
    cudaMalloc(&d_cellStart, (numCells+1)*sizeof(int));
    cudaMemcpy(d_cellStart, cellStart, (numCells+1)*sizeof(int), cudaMemcpyHostToDevice);


    float* d_pmap;   
    cudaMalloc(&d_pmap, (width*height)*sizeof(float));



//kernel initialization
    dim3 DimBlock(16, 16);
    dim3 DimGrid((width  + DimBlock.x - 1) / DimBlock.x,
                (height + DimBlock.y - 1) / DimBlock.y);

//device execution
    std::cout<<"Starting GPU cutoff computation"<<std::endl;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    kernelMult<<<DimGrid,DimBlock>>>(d_pmap,width,height,z,od_ps,dimX, dimY,dimZ,cutoff,d_cellStart);
    cudaError_t e = cudaGetLastError();            // launch errors
    if (e != cudaSuccess) printf("launch: %s\n", cudaGetErrorString(e));
    e = cudaDeviceSynchronize();                   // execution errors
    if (e != cudaSuccess) printf("run: %s\n", cudaGetErrorString(e));
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    

    float time = 0;
    cudaEventElapsedTime(&time, start, stop);

//retrive data to the host
    cudaMemcpy(pmap, d_pmap, (width*height)*sizeof(float), cudaMemcpyDeviceToHost);
//deallocation device memory
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_pmap);
    cudaFree(od_ps);
    cudaFree(d_cellStart);
    delete[] o_ps;

    return duration.count()+time;

}