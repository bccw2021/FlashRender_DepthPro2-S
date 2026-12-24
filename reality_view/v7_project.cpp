// RGB-D to a new calibrated pinhole, pixel centers at i + 0.5.
// Stride-6 bytes: RGB, clipped inverse depth, splat weight, distance from source border.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
struct Sum {float r=0,g=0,b=0,w=0,edge=0,z=1e8f;};
extern "C" void project7(int w,int h,const float *p,const uint8_t *rgb,
                           const float *depth,uint8_t *out){
    static thread_local std::vector<Sum> grid;
    grid.assign(w*h,Sum{});
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        int i=x+w*y;
        float z=depth[i];
        if(!std::isfinite(z)||z<.6f)continue;
        float u=x+.5f,v=y+.5f;
        float X=(p[0]*u+p[1]*v+p[2])*z+p[3];
        float Y=(p[4]*u+p[5]*v+p[6])*z+p[7];
        float Z=(p[8]*u+p[9]*v+p[10])*z+p[11];
        if(Z<.6f)continue;
        u=X/Z-.5f;v=Y/Z-.5f;
        if(u<=-1||v<=-1||u>=w||v>=h)continue;
        float edge=std::min({x+1,w-x,y+1,h-y,40})/40.f;
        int a=floorf(u),b=floorf(v);
        float du=u-a,dv=v-b;
        for(int r=0;r<2;r++)for(int c=0;c<2;c++){
            if(a+c<0||a+c>=w||b+r<0||b+r>=h)continue;
            float q=(c?du:1-du)*(r?dv:1-dv);
            if(q<.035f)continue;
            Sum &s=grid[a+c+(b+r)*w];
            if(Z>1.045f*s.z)continue;
            if(Z*1.045f<s.z)s=Sum{};
            s.z=fminf(s.z,Z);
            s.r+=q*rgb[i*3];s.g+=q*rgb[i*3+1];s.b+=q*rgb[i*3+2];
            s.w+=q;s.edge+=q*edge;
        }
    }
    for(int i=0;i<w*h;i++){
        auto &q=grid[i];
        if(q.w<.13f)continue;
        uint8_t *s=out+i*6;
        s[0]=q.r/q.w+.5f;s[1]=q.g/q.w+.5f;s[2]=q.b/q.w+.5f;
        s[3]=fminf(255,1020.f/q.z+.5f);
        s[4]=fminf(255,255*q.w+.5f);s[5]=fminf(255,255*q.edge/q.w+.5f);
    }
}
