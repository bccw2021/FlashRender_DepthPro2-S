// Point memory with time stamps, independent vehicle motion and visibility checks.
// Layout per observed pixel: RGBZ and P(vehicle), vx, vz, P(lateral).
#include <cuda_runtime.h>
#include <cstdint>
using Key=unsigned long long;
constexpr float C=.984807753f, S=.173648178f;
struct Pixel {float4 a,b;};
struct K {int w,h;float fx,fy,cx,cy;};
__device__ float sat(float x){return fminf(1.f,fmaxf(0.f,x));}
__device__ float4 mix4(float4 a,float4 b,float w){
    return {a.x+(b.x-a.x)*w,a.y+(b.y-a.y)*w,a.z+(b.z-a.z)*w,a.w+(b.w-a.w)*w};
}
__device__ Pixel at(const Pixel* p,K k,float u,float v){
    u=fmaxf(0.f,fminf(u-.5f,k.w-1.f)); v=fmaxf(0.f,fminf(v-.5f,k.h-1.f));
    int i=int(u),j=int(v);
    int a=j*k.w+i,b=a+(i+1<k.w),d=(j+1<k.h)*k.w;
    float x=u-i,y=v-j;
    return {mix4(mix4(p[a].a,p[b].a,x),mix4(p[a+d].a,p[b+d].a,x),y),
            mix4(mix4(p[a].b,p[b].b,x),mix4(p[a+d].b,p[b+d].b,x),y)};
}
__device__ void put(float *out,int i,float4 rgb){
    out[3*i]=rgb.x;out[3*i+1]=rgb.y;out[3*i+2]=rgb.z;
}
__device__ float dot(const float *r,float x,float y,float z){
    return r[0]*x+r[1]*y+r[2]*z;
}
__global__ void splat(K k,const Pixel* past,const Pixel* now,const float* a,const float* b,
                      const float* targetZ,Key *keys,int lag,int mode){
    int n=k.w*k.h,i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
    if(i>=n)return;
    a+=j*16;b+=j*16;
    Pixel p=past[j*n+i];
    float z=p.a.w;
    if(z<.5f||z>85)return;
    float x=(i%k.w+.5f-k.cx)*z/k.fx,y=(i/k.w+.5f-k.cy)*z/k.fy;
    bool actor=mode!=2 && p.b.x>.5f;
    if(actor && lag>8)return;
    if(actor && mode==0){
        x+=p.b.y*(.05f*lag);z+=p.b.z*(.05f*lag);
    }
    float X=dot(a,x,y,z)+(a[3]-b[3]),Y=dot(a+4,x,y,z)+(a[7]-b[7]),Z=dot(a+8,x,y,z)+(a[11]-b[11]);
    x=b[0]*X+b[4]*Y+b[8]*Z;y=b[1]*X+b[5]*Y+b[9]*Z;z=b[2]*X+b[6]*Y+b[10]*Z;
    float depth=S*(y+1.5f)+C*z;
    if(depth<.5f || z<.5f)return;
    float u=k.fx*x/depth+k.cx,v=k.fy*(C*(y+1.5f)-S*z)/depth+k.cy;
    if(u<0||v<0||u>=k.w||v>=k.h)return;
    int idx=j*n+int(v)*k.w+int(u);
    if(isfinite(targetZ[idx]))return;
    float su=k.fx*x/z+k.cx,sv=k.fy*y/z+k.cy;
    if(su<0||sv<0||su>=k.w||sv>=k.h)return;
    Pixel q=now[j*n+int(sv)*k.w+int(su)];
    float delta=(q.a.w-z)/z;
    float diff=(fabsf(p.a.x-q.a.x)+fabsf(p.a.y-q.a.y)+fabsf(p.a.z-q.a.z))/3;
    bool same=fabsf(delta)<.16f && diff<.14f;
    bool behind=delta<-.18f && z>7 && !actor && (mode==2||p.b.x<.28f);
    if(!same&&!behind)return;
    if(actor && (q.b.x<.4f||diff>.10f))return;
    float quality=sat(1-.009f*lag-(behind?.31f:diff+.55f*fabsf(delta))-(actor?.13f:0));
    // Primary sort by confidence band, then nearest depth. Remaining bits break ties.
    Key rank=Key(quality*32);
    unsigned rgb=(unsigned(p.a.x*255+.5f)<<16)|(unsigned(p.a.y*255+.5f)<<8)|unsigned(p.a.z*255+.5f);
    Key key=(rank<<56)|(Key(100000-int(fminf(depth,99.f)*1000))<<32)|(Key(lag)<<24)|rgb;
    atomicMax(keys+idx,key);
}

__global__ void features(K k,const Pixel* frame,const float4* mesh,const Key* keys,float *out,int mode){
    int n=k.w*k.h,i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
    if(i>=n)return;
    bool refine=mode>=4; mode%=4;
    frame+=n*j;mesh+=n*j;
    out+=48*(i+n*j);
    int px=i%k.w,py=i/k.w;
    float x=(px+.5f-k.cx)/k.fx,y=(py+.5f-k.cy)/k.fy;
    float den=C-S*y,hor=S+C*y;
    float u=k.fx*x/den+k.cx;
    float v=k.fy*hor/den+k.cy;
    Pixel sky=at(frame,k,u,v);
    Pixel far=at(frame,k,u,v-k.fy*(1.5f/36.f)/den);
    Pixel mid=at(frame,k,u,v-k.fy*(1.5f/14.f)/den);
    Pixel road=at(frame,k,u,v-k.fy*(1.5f/2.95f)*hor/den);
    float4 here=mesh[i],top=sky.a,bot=hor>.08f?road.a:sky.a;
    int dt=0,db=0;
    if(here.w>0){top=bot=here;}
    else{
        int cap=k.h/3;
        for(int a=1;a<=cap && a<=py;a++)if(mesh[i-a*k.w].w>0){top=mesh[i-a*k.w];dt=a;break;}
        for(int a=1;a<=cap && a+py<k.h;a++)if(mesh[i+a*k.w].w>0){bot=mesh[i+a*k.w];db=a;break;}
    }
    float pt=mode==2?0:sky.b.x;
    // Estimate background from adjacent, farther observations. Do not insert generated colors.
    float4 bg=sky.a;
    float best=-1;
    for(int a=0;a<7;a++){
        int offset=(k.h*(1<<a))/256;
        for(int s=0;s<3;s++){
            int qx=s==0?px:min(max(px+(s==1?offset:-offset),0),k.w-1);
            int qy=s==0?max(py-offset,0):py;
            float4 q=mesh[k.w*qy+qx];
            float score=fminf(1.f,q.w/22.f)-.04f*a;
            if(q.w>0 && score>best){best=score;bg=q;}
        }
    }
    if(best<0 && (sky.a.w<12||pt>.5f))bg=at(frame,k,u,v-.26f*k.h).a;
    if(refine && mode!=2 && here.w==0 && (sky.b.w>.25f || far.b.w>.25f)){
        float4 mean={0,0,0,0};
        for(int radius=1;radius<=8;radius++){
            int d=max(1,k.h*radius/20);
            for(int side=-1;side<=1;side++){
                int tx=min(k.w-1,max(0,px+side*d)),ty=max(0,py-(side?d/2:d));
                float4 q=mesh[ty*k.w+tx];
                if(q.w>max(10.f,sky.a.w*1.25f)){
                    float wt=1.f/radius;
                    mean.x+=wt*q.x;mean.y+=wt*q.y;mean.z+=wt*q.z;mean.w+=wt;
                }
            }
        }
        if(mean.w>0)bg={mean.x/mean.w,mean.y/mean.w,mean.z/mean.w,0};
        else bg=at(frame,k,u,v-.285f*k.h).a;
        sky.a=mix4(sky.a,bg,sat(2*sky.b.w));
        far.a=mix4(far.a,bg,sat(2*far.b.w));
        mid.a=mix4(mid.a,bg,sat(2*mid.b.w));
    }
    Key key=keys[n*j+i];
    float4 hist=key?make_float4(((key>>16)&255)/255.f,((key>>8)&255)/255.f,(key&255)/255.f,0):bg;
    // Keep a soft route for far-plane detail but suppress close vehicles at the wrong depth.
    float mask=sat((pt-.35f)*2.f)*sat((20-sky.a.w)/8);
    put(out,0,mix4(sky.a,bg,mask));put(out,1,mix4(far.a,bg,mode==2?0:sat(far.b.x*2-1)*sat((16-far.a.w)/7)));
    put(out,2,mid.a);put(out,3,road.a);put(out,4,top);put(out,5,bot);put(out,6,hist);put(out,7,bg);
    put(out,8,here);
    out[27]=here.w>0;out[28]=here.w>0?sat(5/here.w):0;
    out[29]=sat(5/sky.a.w);out[30]=sat(5/far.a.w);out[31]=sat(5/mid.a.w);out[32]=sat(5/road.a.w);
    out[33]=pt;out[34]=mode==2?0:far.b.x;out[35]=mode==2?0:mid.b.x;out[36]=mode==2?0:road.b.x;
    out[37]=mode==2?0:sky.b.w;
    out[38]=dt?sat(5/top.w):0;out[39]=db?sat(5/bot.w):0;
    out[40]=dt?3.f*dt/k.h:1;out[41]=db?3.f*db/k.h:1;
    out[42]=(key>>56)/32.f;out[43]=((key>>24)&255)/24.f;
    out[44]=x;out[45]=hor;out[46]=best;out[47]=(u>=0&&u<k.w&&v>=0&&v<k.h);
}
extern "C" int project4(cudaStream_t stream,int w,int h,float fx,float fy,float cx,float cy,int n,
        const Pixel* past,const Pixel* now,const float* a,const float* b,const float* z,Key* keys,int lag,int mode){
    splat<<<dim3((w*h+255)/256,n),256,0,stream>>>({w,h,fx,fy,cx,cy},past,now,a,b,z,keys,lag,mode);
    return cudaGetLastError();
}
extern "C" int compose4(cudaStream_t stream,int w,int h,float fx,float fy,float cx,float cy,int n,
        const Pixel* now,const float4* mesh,const Key* keys,float* result,int mode){
    features<<<dim3((w*h+255)/256,n),256,0,stream>>>({w,h,fx,fy,cx,cy},now,mesh,keys,result,mode);
    return cudaGetLastError();
}
