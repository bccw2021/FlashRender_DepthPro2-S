// Reference CPU rasterizer for the offline experiment. Vertices are pixel centers.
#include <algorithm>
#include <cmath>
#include <vector>

struct Point { float x,y,z,srcZ,u,v; };
extern "C" void render(int w,int h,float fx,float fy,float cx,float cy,
                        float height,float pitch,float jump,
                        const float *depth,float *uv,float *buffer) {
    const float c=std::cos(pitch), s=std::sin(pitch);
#ifdef V4_PARALLEL
    static thread_local std::vector<Point> points;
    points.resize(w*h);
    Point *q=points.data();
#pragma omp parallel for num_threads(4) schedule(static)
#else
    std::vector<Point> q(w*h);
#endif
    for(int i=0;i<w*h;i++){
#ifdef V4_PARALLEL
        q[i].z=0;
#endif
        float z=depth[i];
        if(!std::isfinite(z)||z<.5f||z>80.f) continue;
        float u=i%w, v=i/w;
        float y=(v+.5f-cy)*z/fy+height, d=y*s+z*c;
        if(d<=.1f) continue;
        q[i]={(u+.5f-cx)*z/d+cx-.5f,fy*(y*c-z*s)/d+cy-.5f,d,z,u,v};
    }
#ifdef V4_PARALLEL
    // Each output stripe exclusively owns its Z buffer. Omit source rows whose
    // projected bounds cannot touch this stripe. Preserve source order within it.
    std::vector<float> lo(h,h),hi(h,-1);
#pragma omp parallel for num_threads(4) schedule(static)
    for(int j=0;j<h;j++){
        float a=h,b=-1;
        for(int i=j*w;i<(j+1)*w;i++) if(q[i].z>0){
            a=std::min(a,q[i].y); b=std::max(b,q[i].y);
        }
        lo[j]=a-.001f;hi[j]=b+.001f;
    }
#pragma omp parallel for num_threads(4) schedule(dynamic,1)
    for(int band=0;band<8;band++){
        int start=h*band/8,stop=h*(band+1)/8;

#endif
    auto tri=[&](const Point &a,const Point &b,const Point &e){
        if(a.z<=0||b.z<=0||e.z<=0) return;
        if(std::max({a.srcZ,b.srcZ,e.srcZ})>jump*std::min({a.srcZ,b.srcZ,e.srcZ})) return;
        float dx=b.x-a.x,dy=b.y-a.y, ex=e.x-a.x,ey=e.y-a.y;
        float det=dx*ey-ex*dy;
        if(det<1e-6f) return; // reject back-facing or folded triangles
        int x0=std::max(0,int(std::ceil(std::min({a.x,b.x,e.x})-.0002f)));
        int x1=std::min(w-1,int(std::floor(std::max({a.x,b.x,e.x})+.0002f)));
#ifdef V4_PARALLEL
        int y0=std::max(start,int(std::ceil(std::min({a.y,b.y,e.y})-.0002f)));
        int y1=std::min(stop-1,int(std::floor(std::max({a.y,b.y,e.y})+.0002f)));
#else
        int y0=std::max(0,int(std::ceil(std::min({a.y,b.y,e.y})-.0002f)));
        int y1=std::min(h-1,int(std::floor(std::max({a.y,b.y,e.y})+.0002f)));
#endif
        for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++){
            float l=((x-a.x)*ey-(y-a.y)*ex)/det;
#ifdef V4_PARALLEL
            float m=std::fma(-(x-a.x),dy,(y-a.y)*dx)/det;
#else
            float m=((y-a.y)*dx-(x-a.x)*dy)/det;
#endif
            float n=1-l-m;
            if(std::min({n,l,m})<-.0002f) continue;
            l/=b.z; m/=e.z; n/=a.z;
            float z=1.f/(n+l+m);
            int i=y*w+x;
            if(z<=0||z>=buffer[i]) continue;
            buffer[i]=z;
            uv[2*i]=(n*a.u+l*b.u+m*e.u)*z;
            uv[2*i+1]=(n*a.v+l*b.v+m*e.v)*z;
        }
    };
#ifdef V4_PARALLEL
    for(int row=0;row<h-1;row++){
        if(std::min(lo[row],lo[row+1])>=stop || std::max(hi[row],hi[row+1])<start)continue;
        for(int i=w*row;i<w*(row+1)-1;i++){
            tri(q[i],q[i+1],q[i+w]);
            tri(q[i+1],q[i+w+1],q[i+w]);
        }
    }
    }
#else
    for(int i=0;i<w*(h-1);i++){
        if(i%w==w-1) continue;
        tri(q[i],q[i+1],q[i+w]);
        tri(q[i+1],q[i+w+1],q[i+w]);
    }
#endif
}
