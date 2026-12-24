// Causal RGB-D keyframes, projected through world into the current virtual camera.
// One nearest point per historical time and target pixel. No dilation or generated color.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using byte=uint8_t;
struct Sample {float z=0; byte r=0,g=0,b=0;};
static inline bool match(Sample a, Sample b) {
    return b.z>0 && std::abs(a.z-b.z)<=.09f*std::min(a.z,b.z)+.12f &&
        std::abs(a.r-b.r)+std::abs(a.g-b.g)+std::abs(a.b-b.b)<=93;
}
extern "C" void memory8(int w,int h,int n,const float* matrices,const byte* const *rgb,
    const float* const *depth,const byte* holes,const byte* ages,byte* output,float* distance){
    const int pixels=w*h;
    static thread_local std::vector<Sample> points;
    points.assign(pixels*n,Sample{});
    for(int k=0;k<3*n;k++) {
        if(!rgb[k]) continue;
        auto frame=points.data()+pixels*(k/3);
        auto m=matrices+12*k;
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            int i=x+y*w;
            float z=depth[k][i], u=x+.5f,v=y+.5f;
            if(!(z>=1.f && z<=95.f))continue;
            float Z=(m[8]*u+m[9]*v+m[10])*z+m[11];
            if(Z<1.f)continue;
            float X=((m[0]*u+m[1]*v+m[2])*z+m[3])/Z;
            float Y=((m[4]*u+m[5]*v+m[6])*z+m[7])/Z;
            if(X<0||Y<0||X>=w||Y>=h)continue;
            int j=int(Y)*w+int(X);
            if(!holes[j])continue;
            auto &cur=frame[j];
            if(cur.z && cur.z<=Z)continue;
            auto p=rgb[k]+3*i;
            cur={Z,p[0],p[1],p[2]};
        }
    }
    for(int i=0;i<pixels;i++){
        if(!holes[i])continue;
        auto obs=points[i];
        int best=1;
        for(int a=1;a<n-1;a++){
            auto p=points[a*pixels+i];
            if(!p.z)continue;
            // Veto history that conflicts with a current direct observation.
            if(obs.z && std::abs(obs.z-p.z)>.15f*obs.z+.25f)continue;
            int count=1;
            float R=p.r,G=p.g,B=p.b,depthsum=p.z;
            for(int b=a+1;b<n;b++){
                auto q=points[b*pixels+i];
                if(!match(p,q))continue;
                R+=q.r;G+=q.g;B+=q.b;depthsum+=q.z;
                ++count;
            }
            if(count<=best)continue;
            best=count;
            byte *v=output+i*6;
            v[0]=R/count+.5f;v[1]=G/count+.5f;v[2]=B/count+.5f;
            v[3]=std::min(255,51*count);v[4]=ages[a];v[5]=std::min(255.f,1020.f*count/depthsum+.5f);
            distance[i]=depthsum/count;
        }
    }
}
