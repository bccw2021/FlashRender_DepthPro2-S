// Deterministic calibrated dual-camera street scenes. All dimensions are metres.
// World X right, Y up, Z forward. Both cameras query the same objects and clock.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {
struct RGB {
    float r,g,b;
    RGB operator*(float a) const {return {r*a,g*a,b*a};}
    RGB operator+(RGB c) const {return {r+c.r,g+c.g,b+c.b};}
};
float clip(float x){return std::clamp(x,0.f,1.f);}
float fract(float x){return x-std::floor(x);}
float noise(float x,float z){
    uint32_t v=uint32_t(int(std::floor(x*14)))*1973u+uint32_t(int(std::floor(z*14)))*9277u;
    v=(v^(v>>13))*1274126177u;
    return ((v^(v>>16))&255)/255.f-.5f;
}
struct Camera{
    int w,h;
    float f,eye,c,s,dx,dz;
    std::vector<float> depth;
    std::vector<RGB> color;
#ifdef V4_LABELS
    uint8_t *labels=nullptr;
    int8_t *velocity=nullptr;
    int kind=0;
    float vx=0, vz=0;
    void mark(int idx,int label){
        if(!labels)return;
        labels[idx]=label;
        velocity[idx*2]=std::round(vx*8);
        velocity[idx*2+1]=std::round(vz*8);
    }
#endif
    Camera(int W,int H,float F,float Y,float pitch,float X,float Z):
        w(W),h(H),f(F),eye(Y),c(cosf(pitch)),s(sinf(pitch)),dx(X),dz(Z),
        depth(w*h,1e5f),color(w*h){}
    void ground(float asphalt,float cross){
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            int i=y*w+x;
            float v=(y+.5f-h*.5f)/f;
            float a=v*c+s;
            if(a<=0){
                float k=clip(-a*1.9f);
                color[i]=RGB{207,222,231}*(1-k)+RGB{77,143,198}*k;
                continue;
            }
            float d=eye/a;
            float X=dx+(x+.5f-w*.5f)*d/f,Z=dz+d*(c-v*s);
            depth[i]=d;
            float l=fabsf(X), stripe=std::min(fabsf(l-1.8f),fabsf(l-5.4f));
            RGB road=RGB{82,87,92}*asphalt;
            if(l>5.9f) road=l<7.9f?RGB{165,162,153}:RGB{88,120,72};
            else if(fabsf(l-5.65f)<.055f) road={235,190,64};
            else if((stripe<.075f&&(l>3||fract(Z/7)<.45f)) ||
                    (Z>cross&&Z<cross+3.4f&&fract(X*1.55f)<.55f) ||
                    fabsf(Z-cross+1.3f)<.12f) road={221,219,204};
            color[i]=road*(1+noise(X,Z)*.12f);
#ifdef V4_LABELS
            if(l<=5.9f && road.r>210)mark(i,2);
#endif
        }
    }
    // Ray-box intersection in camera Z units. Restrict work to a projected AABB.
    void box(float x,float y,float z,float w0,float h0,float l0,RGB col,bool windows=false){
        float xl=x-dx-w0/2,xr=xl+w0,yl=y-eye,yr=yl+h0,zl=z-dz-l0/2,zr=zl+l0;
        if(zr<.1f)return;
        float left=w,top=h,right=0,bottom=0;
        for(float a:{xl,xr})for(float b:{yl,yr})for(float e:{zl,zr}){
            float d=e*c-b*s;
            if(d<.01f)d=.01f;
            float u=w*.5f+a*f/d,v=h*.5f+(-b*c-e*s)*f/d;
            left=std::min(u,left);right=std::max(u,right);top=std::min(v,top);bottom=std::max(v,bottom);
        }
        if(xl<0&&xr>0&&zl<.1f){left=0;right=w;bottom=h;}
        for(int j=std::max(0,int(top));j<std::min(h,int(bottom)+1);j++){
            float v=(j+.5f-h*.5f)/f, ry=-v*c-s,rz=c-v*s;
            if(fabsf(ry)<1e-7f)ry=1e-7f;
            float ay=yl/ry,by=yr/ry,az=zl/rz,bz=zr/rz;
            if(ay>by)std::swap(ay,by);
            float t0=std::max(ay,az),t1=std::min(by,bz);
            if(t1<t0)continue;
            for(int i=std::max(0,int(left));i<std::min(w,int(right)+1);i++){
                float rx=(i+.5f-w*.5f)/f;
                float ax=xl/rx,bx=xr/rx;
                if(ax>bx)std::swap(ax,bx);
                float d=std::max(ax,t0);
                int idx=j*w+i;
                if(d<.05f||d>=depth[idx]||d>std::min(bx,t1))continue;
                depth[idx]=d;
#ifdef V4_LABELS
                mark(idx,kind);
#endif
                RGB shade=col*(d==ay?1.12f:(d==ax?.74f:.9f));
                if(windows&&d!=ay&&fract((eye+d*ry)/3.25f)>.31f &&
                   fract(((d==ax?dz+d*rz:dx+d*rx)+1000)/2.2f)<.72f)
                    shade=RGB{57,86,110}*(d==ax?.8f:1.05f);
                color[idx]=shade;
            }
        }
    }
    void car(float x,float z,float k,RGB paint){
        RGB tire{24,26,30},glass{46,66,81};
        box(x,.01,z,2.16,.016,4.65,{42,48,52});
        for(float sign:{-1.f,1.f})for(float b:{-1.f,1.f})
            box(x+.81f*sign,.02,z+1.34f*b,.23,.58,.64,tire);
        box(x,.24,z,1.88,.77*k,4.24,paint);
        box(x,.24+.77*k,z-.14,1.62,.50*k,2.66,glass);
        box(x,.24+1.27*k,z-.14,1.65,.07,2.7,paint);
        for(float sign:{-1.f,1.f}){
            box(x+.69*sign,.24+.48*k,z-2.135,.41,.155,.07,{234,40,36});
            box(x+.92*sign,.24+.85*k,z+.6,.27,.12,.19,paint);
        }
        box(x,.45,z-2.14,.43,.17,.08,{229,224,192});
        box(x,.27,z-2.15,1.84,.10,.1,tire);
    }
};
}
#ifdef V13_DEPTH
extern "C" void street_depth(int w,int h,float f,int seed,float seconds,float speed,float up,
                             float pitch, uint8_t *rgb, float *out_depth){
#else
extern "C" void street(int w,int h,float f,int seed,float seconds,float speed,float up,
                       float pitch, uint8_t *rgb){
#endif
    std::mt19937 rng(seed);
    auto r=[&](float a,float b){return a+(b-a)*std::generate_canonical<float,24>(rng);};
    Camera cam(w,h,f,1.45f+up,pitch,r(-.32,.32),speed*seconds);
    float exposure=r(.72,1.06);
    float asphalt=r(.81,1.30),cross=r(16,42);
    cam.ground(asphalt,cross);
    for(int sign:{-1,1}){
        for(float d=-2;d<133;d+=10){
            float b=r(125,211), ht=r(4,25);
            cam.box(sign*14,0,d,10,ht,9.7,{b,b*r(.87,1),b*r(.76,1.03)},true);
            cam.box(sign*14,ht,d,10.3,.19,10,{117,121,119});
            if(r(0,1)>.18f){
                cam.box(sign*7.6,0,d,.31,3.5,.31,{89,72,65});
                for(int n=0;n<7;n++){
                    float x=sign*7.6+r(-1.1,1.1),y=r(2.35,4.55),z=d+r(-1,1),g=r(61,119);
                    cam.box(x,y,z,1.9,1.85,2.15,{g*.61f,g,g*.56f});
                }
            }
            if(d>1){
                cam.box(sign*6.25,0,d+3,.1,6.4,.1,{68,75,76});
                cam.box(sign*5.35,6.3,d+3,2,.11,.14,{86,95,100});
                cam.box(sign*4.25,6.22,d+3,.63,.17,.33,{187,191,181});
            }
        }
    }
    cam.box(-5.8,0,cross,.15,5.5,.15,{57,70,75});
    cam.box(-1,5.4,cross,9.7,.13,.13,{57,70,75});
    for(int lane:{-1,0,1}){
        cam.box(lane*3.6,4.4,cross,.48,1,.4,{29,36,39});
        cam.box(lane*3.6,4.52,cross-.23,.23,.26,.09,{26,226,151});
        for(float d=r(8,16);d<88;d+=r(13,25)){
            const RGB paints[]={{172,51,43},{33,55,81},{215,219,212},{80,98,111},{45,46,49},{165,160,150}};
            RGB paint=paints[rng()%6];
            float x=lane*3.6f+r(-.34,.34), z=d+r(0,11)*seconds,k=r(.87,1.28);
            cam.car(x,z,k,paint);
        }
    }
    for(int i=0;i<w*h;i++){
#ifdef V13_DEPTH
        out_depth[i]=cam.depth[i];
#endif
        float mist=cam.depth[i]>1e4?0:clip((cam.depth[i]-9)*.0034f);
        RGB color=(cam.color[i]*(1-mist)+RGB{195,209,222}*mist)*exposure;
        int j=3*i;
        for(float a:{color.r,color.g,color.b})rgb[j++]=uint8_t(std::clamp(a,0.f,255.f));
    }
}
