// Fused inference equivalent of the layered readout, with an optional one-step
// color history. Never blend valid projection pixels or feed predictions into 3D maps.
#include <cuda_runtime.h>
struct Grid {
    int a,b,c,d; float u,v;
    __device__ Grid(int w,int h,float x,float y) {
        x=fminf(w-1,fmaxf(0,x)); y=fminf(h-1,fmaxf(0,y));
        int i=int(x),j=int(y);
        a=j*w+i; b=a+(i+1<w); c=a+w*(j+1<h);d=c+b-a;
        u=x-i;v=y-j;
    }
    template<int n> __device__ float get(const float* p,int k){
        return ((1-u)*p[a*n+k]+u*p[b*n+k])*(1-v)+((1-u)*p[c*n+k]+u*p[d*n+k])*v;
    }
};
template<int n> __device__ void norm(float* a) {
    float m=a[0],sum=0;
    for(int j=1;j<n;j++)m=fmaxf(m,a[j]);
    for(int j=0;j<n;j++){a[j]=__expf(a[j]-m);sum+=a[j];}
    for(int j=0;j<n;j++)a[j]/=sum;
}
__device__ float sat(float x){return fminf(1.f,fmaxf(0.f,x));}
__global__ void readout(int w,int h,float fx,float fy,float cx,float cy,
      const float* src,const float* features,const float* prior,const float* cloud,const float* output,
      const float* previous,float* raw,float* final,float* inv,float* logit,int bgonly,float strength) {
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=w*h;
    if(i>=n)return;
    float X=i%w+.5f,Y=i/w+.5f;
    Grid grid(208,128,X*(208.f/w)-.5f,Y*(128.f/h)-.5f);
    float y[16];
    #pragma unroll
    for(int j=0;j<16;j++)y[j]=grid.get<16>(output,j);
    const float* base=features+48*i;
    norm<4>(y);
    float z=y[0]*base[39]+y[1]*base[38]+y[2]*base[30]+y[3]*base[29]+.22f*tanhf(y[4]);
    z=fminf(1.4f,fmaxf(.01f,z));
    inv[i]=z;logit[i]=y[5];
    if(base[27]>.5f){
        for(int j=0;j<3;j++)raw[j*n+i]=final[j*n+i]=prior[j*n+i];
        return;
    }
    float fg=bgonly?0:1.f/(1.f+__expf(-y[5]));
    float q=(Y-cy)/fy,den=.98480775f-.17364818f*q;
    Grid ray(w,h,cx+(X-cx)/den-.5f,cy+fy*(.17364818f+.98480775f*q-.3f*z)/den-.5f);
    float trust=sat(grid.get<5>(cloud,4));
    norm<4>(y+6);norm<3>(y+13);
    float diff=0;
    #pragma unroll
    for(int j=0;j<3;j++){
        int idx=j*n+i;
        float warp=ray.get<3>(src,j);
        float object=trust*grid.get<5>(cloud,j)+(1-trust)*base[15+j];
        float vehicle=sat(y[6]*prior[idx]+y[7]*base[15+j]+y[8]*warp+y[9]*object+.25f*tanhf(y[10+j]));
        float bg=y[13]*prior[idx]+y[14]*base[12+j]+y[15]*warp;
        raw[idx]=fg*vehicle+(1-fg)*bg;
        if(previous)diff+=fabsf(previous[idx]-raw[idx]);
    }
    float weight=strength*sat(1-diff/.72f)*(1-.70f*fg);
    for(int j=0;j<3;j++){
        int idx=j*n+i;
        final[idx]=previous?raw[idx]+weight*(previous[idx]-raw[idx]):raw[idx];
    }
}

extern "C" int finish6(cudaStream_t stream,int w,int h,float fx,float fy,float cx,float cy,
      const float* src,const float* features,const float* prior,const float* cloud,const float* output,
      const float* previous,float* raw,float* final,float* inv,float* logit,int bgonly,float strength) {
    readout<<<(w*h+255)/256,256,0,stream>>>(w,h,fx,fy,cx,cy,src,features,prior,cloud,output,
                    previous,raw,final,inv,logit,bgonly,strength);
    return cudaGetLastError();
}
