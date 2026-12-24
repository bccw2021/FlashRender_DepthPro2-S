// Hash observed static points into a fixed-size world-coordinate voxel cache.
// Query first, then atomically choose and write one recent observation per slot.
// Stream order makes all reads use strictly earlier observations.
#include "v4_geometry.cu"
constexpr unsigned slots=1u<<19;
struct Cell {float x,y,z;unsigned rgb;};
__device__ float3 world(const float* a,float x,float y,float z){
    return {dot(a,x,y,z)+a[3],dot(a+4,x,y,z)+a[7],dot(a+8,x,y,z)+a[11]};
}
__device__ float3 camera(const float* b,float3 p){
    float X=p.x-b[3],Y=p.y-b[7],Z=p.z-b[11];
    return {b[0]*X+b[4]*Y+b[8]*Z,b[1]*X+b[5]*Y+b[9]*Z,b[2]*X+b[6]*Y+b[10]*Z};
}
__device__ unsigned slot(float3 p){
    unsigned x=__float2int_rd(p.x*10),y=__float2int_rd(p.y*10),z=__float2int_rd(p.z*10);
    return (x*73856093u^y*19349663u^z*83492791u)&(slots-1);
}
template<bool write>
__global__ void insert5(K k,const Pixel* cur,const float *pose,Key* owners,Cell* cells,unsigned time){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=k.w*k.h)return;
    Pixel q=cur[i];
    float z=q.a.w;
    if(z<3||z>80||q.b.x>.12f)return;
    float3 p=world(pose,(i%k.w+.5f-k.cx)*z/k.fx,(i/k.w+.5f-k.cy)*z/k.fy,z);
    unsigned at=slot(p);
    Key tag=(Key(time)<<32)|i;
    if(!write)atomicMax(owners+at,tag);
    else if(owners[at]==tag){
        unsigned color=(unsigned(q.a.x*255+.5f)<<16)|(unsigned(q.a.y*255+.5f)<<8)|unsigned(q.a.z*255+.5f);
        cells[at]={p.x,p.y,p.z,color};
    }
}
__global__ void retrieve(K k,const Pixel* cur,const float* pose,const Key* owners,
                         const Cell* cells,const float *zt,Key *cached,unsigned time){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=slots)return;
    unsigned then=owners[i]>>32;
    if(!then||then>=time)return;
    Cell c=cells[i];
    float3 p=camera(pose,{c.x,c.y,c.z});
    float depth=S*(p.y+1.5f)+C*p.z;
    if(depth<2||depth>85||p.z<1.5f)return;
    float u=k.fx*p.x/depth+k.cx,v=k.fy*(C*(p.y+1.5f)-S*p.z)/depth+k.cy;
    if(u<0||u>=k.w||v<0||v>=k.h)return;
    int idx=int(v)*k.w+int(u);
    if(isfinite(zt[idx]))return;
    float x=k.fx*p.x/p.z+k.cx,y=k.fy*p.y/p.z+k.cy;
    if(x<0||x>=k.w||y<0||y>=k.h)return;
    Pixel now=cur[int(y)*k.w+int(x)];
    float ratio=now.a.w/p.z;
    float dif=(fabsf(float(c.rgb>>16)/255-now.a.x)+fabsf(float((c.rgb>>8)&255)/255-now.a.y)
               +fabsf(float(c.rgb&255)/255-now.a.z))/3;
    bool same=fabsf(ratio-1)<.13f&&dif<.11f&&now.b.x<.35f;
    bool back=ratio<.8f && now.b.x>.4f && p.z>8;
    if(!same&&!back)return;
    unsigned age=min(255u,time-then);
    unsigned q=(same?23:16)-min(10u,age/7);
    Key key=(Key(q)<<56)|(Key(100000-int(depth*1000))<<32)|(Key(age)<<24)|c.rgb;
    atomicMax(cached+idx,key);
}

extern "C" int map5(cudaStream_t stream,int w,int h,float fx,float fy,float cx,float cy,int n,
        const Pixel* cur,const float* poses,const float* zt,Key* history,Key* owners,
        Cell* cells,unsigned time){
    K k{w,h,fx,fy,cx,cy};
    const int blocks=(w*h+255)/256;
    for(int i=0;i<n;i++,time++){
        int offset=i*w*h;
        if(time>1)retrieve<<<slots/256,256,0,stream>>>(k,cur+offset,poses+i*16,owners,cells,zt+offset,history+offset,time);
        insert5<false><<<blocks,256,0,stream>>>(k,cur+offset,poses+i*16,owners,cells,time);
        insert5<true><<<blocks,256,0,stream>>>(k,cur+offset,poses+i*16,owners,cells,time);
    }
    return cudaGetLastError();
}

// Two candidate warps of the preceding high-view prediction. A raw per-frame
// candidate is retained for exactly one step, separate from the world map.
__device__ float3 sample3(K k,const float *p,float u,float v){
    u=fminf(k.w-1.f,fmaxf(0.f,u-.5f));v=fminf(k.h-1.f,fmaxf(0.f,v-.5f));
    int x=int(u),y=int(v),a=3*(x+y*k.w),b=a+3*(x+1<k.w),d=3*k.w*(y+1<k.h);
    float w=u-x,h=v-y,value[3];
    for(int i=0;i<3;i++)value[i]=(p[i+a]*(1-w)+p[i+b]*w)*(1-h)+(p[i+a+d]*(1-w)+p[i+b+d]*w)*h;
    return {value[0],value[1],value[2]};
}
__global__ void temporal(K k,const float *raw,const float *previous,const float *poses,
        const float *prior,const Pixel *obs,const Key *history,const float *base,float *features,bool cold){
    int n=k.w*k.h,i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
    if(i>=n)return;
    int idx=j*n+i;
    const float *p=raw+idx*3,*in=base+idx*48;
    float *f=features+idx*24;
    const float *prev=j?raw+(j-1)*n:previous,*cur=poses+j*16,*old=j?cur-16:prior;
    float x=(i%k.w+.5f-k.cx)/k.fx,y=(i/k.w+.5f-k.cy)/k.fy;
    float den=C-S*y,hor=S+C*y;
    Pixel ray=at(obs+j*n,k,k.fx*x/den+k.cx,k.fy*hor/den+k.cy);
    float depth=ray.b.x>.4f?32.f:fminf(80,fmaxf(9,ray.a.w));
    if(hor>.16f)depth=2.95f/hor;
    if(history[idx])depth=(100000-int((history[idx]>>32)&0xffffff))*.001f;
    if(in[27]&&in[28]>.001f)depth=5/in[28];
    float3 a=world(cur,x*depth,hor*depth-1.5f,den*depth);
    float3 b=camera(old,a);
    float d=C*b.z+S*(b.y+1.5f);
    float u=k.cx+k.fx*b.x/fmaxf(1,d),v=k.cy+k.fy*(C*(b.y+1.5f)-S*b.z)/fmaxf(1,d);
    bool ok=!(cold&&j==0)&&d>1&&u>.5f&&v>.5f&&u<k.w-.5f&&v<k.h-.5f;
    float3 t=ok?sample3(k,prev,u,v):float3{p[0],p[1],p[2]};
    f[3]=t.x;f[4]=t.y;f[5]=t.z;
    for(int c=0;c<3;c++){
        f[c]=p[c];
        f[6+c]=(cold&&j==0)?p[c]:prev[3*i+c];
        f[9+c]=history[idx]?in[18+c]:p[c];
        f[12+c]=in[21+c];
    }
    f[15]=in[27];f[16]=in[33];f[17]=in[37];f[18]=in[42];f[19]=ok;
    f[20]=in[40];f[21]=in[41];f[22]=in[29];f[23]=hor;
}
extern "C" int fuse5(cudaStream_t stream,int w,int h,float fx,float fy,float cx,float cy,int n,
        const float* raw,const float* previous,const float* poses,const float* prior,const Pixel* obs,
        const Key* hist,const float* base,float* out,int cold){
    temporal<<<dim3((w*h+255)/256,n),256,0,stream>>>({w,h,fx,fy,cx,cy},raw,previous,poses,prior,obs,hist,base,out,cold);
    return cudaGetLastError();
}
