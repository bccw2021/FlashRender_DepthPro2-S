// Separate static and per-object RGB-D layers. Raw frames live in a CUDA ring.
#include <cuda_runtime.h>
#include <cstdint>
#ifndef MAX_TIMES
#define MAX_TIMES 6
#endif
using U=unsigned long long;
using B=unsigned char;
constexpr int W=416,H=256,N=W*H,CAP=24;
constexpr U MISS=~0ULL;
__global__ void project(int frames, const float* mat,const int* tags,const int* slots,
                        const B* ids,const float* z,const B* holes,U* nearest){
    int t=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
    int slot=slots[t];
    if(i>=N||slot<0)return;
    int y=i/W,x=i-y*W;
    int idx=ids[slot*(N/4)+(y/2)*(W/2)+x/2];
    int key=CAP*t+idx;
    if(tags[key]<0)return;
    float d=z[slot*N+i];
    if(!(d>=1.f&&d<=95.f))return;
    const float* m=mat+key*12;
    float u=x+.5f,v=y+.5f;
    float Z=(m[8]*u+m[9]*v+m[10])*d+m[11];
    if(Z<1.f || Z>120.f)return;
    float X=((m[0]*u+m[1]*v+m[2])*d+m[3])/Z;
    float Y=((m[4]*u+m[5]*v+m[6])*d+m[7])/Z;
    if(!(X>=0&&Y>=0&&X<W&&Y<H))return;
    int j=int(Y)*W+int(X);
    if(!holes[j])return;
    // mm depth, global object id and source pixel. Total ordering also breaks ties.
    U pack=(U(Z*1000+.5f)<<46)|(U(tags[key])<<23)|U(slot*N+i);
    atomicMin(nearest+((t/3)*2+(idx!=0))*N+j,pack);
}
__device__ int ident(U v){return (v>>23)&0x7fffff;}
__device__ float distance9(U v){return float(v>>46)*.001f;}
__device__ const B* point(const B* rgb,U v){return rgb+3*(v&0x7fffff);}
__device__ B byte9(float x){return B(fminf(255.f,x+.5f));}
__global__ void combine(int n,const U* grid,const B* rgb,const B* holes,const float* age,B* dst,int guard){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N||!holes[j])return;
    U obs=min(grid[j],grid[N+j]);
    float best=-1;
    B* out=dst+j*8;
    if(obs!=MISS && ident(obs)>0)out[7]=255;
    for(int a=1;a<n;a++) {
        U bg=grid[2*a*N+j],car=grid[(2*a+1)*N+j];
        U v=min(bg,car);
        if(v==MISS)continue;
        float z=distance9(v);
        int id=ident(v);
        if(guard && obs!=MISS){
            float q=distance9(obs);
            if(fabsf(z-q)>.15f*q+.25f || (id && ident(obs)&&id!=ident(obs)))continue;
        }
        const B* p=point(rgb,v);
        float r=0,g=0,b=0,total=0;
        int votes=0;
        for(int l=a;l<n;l++){
            U u=min(grid[(2*l)*N+j],grid[(2*l+1)*N+j]);
            if(u==MISS||ident(u)!=id)continue;
            float d=distance9(u);
            if(fabsf(z-d)>.09f*fminf(z,d)+.12f)continue;
            const B* s=point(rgb,u);
            if(abs(int(p[0])-s[0])+abs(int(p[1])-s[1])+abs(int(p[2])-s[2])>93)continue;
            float w=guard?__expf(-age[l]*(id?5.5f:1.75f)):1.f;
            r+=w*s[0];g+=w*s[1];b+=w*s[2];total+=w;votes++;
        }
        if(votes<2)continue;
        float score=total;
        if(guard&&obs!=MISS && ident(obs)==id)score*=1.35f;
        if(score<=best)continue;
        best=score;
        out[0]=byte9(r/total);out[1]=byte9(g/total);out[2]=byte9(b/total);
        out[3]=byte9(votes*51);out[4]=byte9(age[a]*255.f/.67f);out[5]=byte9(1020.f/z);
        out[6]=id?255:0;
    }
}
extern "C" int warp9(cudaStream_t stream,int n,const float* mat,const int* tags,const int* slots,
    const B* rgb,const B* ids,const float* z,const B* holes,const float* ages,U* nearest,B* dst,int guard){
    if(n<1||n>MAX_TIMES)return 1;
    cudaMemsetAsync(nearest,255,sizeof(U)*2*n*N,stream);
    cudaMemsetAsync(dst,0,8*N,stream);
    project<<<dim3((N+255)/256,n*3),256,0,stream>>>(n,mat,tags,slots,ids,z,holes,nearest);
    combine<<<(N+255)/256,256,0,stream>>>(n,nearest,rgb,holes,ages,dst,guard);
    return (int)cudaGetLastError();
}
