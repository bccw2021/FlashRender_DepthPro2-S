// CPU decoder for the predicted center/scale embedding. One invocation per camera.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using std::vector;
namespace {
constexpr int W=208,H=128,N=W*H,S=16,MAX_K=23, BW=(W+2)/3,BH=(H+2)/3;
struct Vote { float x=0,y=0,w=0,h=0,z=0; };
struct Bin {
    Vote sum;
    int count=0;
    void add(Vote a){
        sum.x+=a.x;sum.y+=a.y;sum.w+=a.w;sum.h+=a.h;sum.z+=a.z;count++;
    }
    Vote mean() const {
        float s=1.f/count;
        return {sum.x*s,sum.y*s,sum.w*s,sum.h*s,sum.z*s};
    }
};
struct Sample {int i;Vote v;int group;};
inline float sq(float a){return a*a;}
inline float dist(Vote a,Vote b){
    return sq((a.x-b.x)/(.5f*(a.w+b.w)+2.f))+sq((a.y-b.y)/(.5f*(a.h+b.h)+2.f))
        +.55f*(sq((a.w-b.w)/(a.w+b.w))+sq((a.h-b.h)/(a.h+b.h)))
        +.21f*sq((a.z-b.z)/(2.f+.25f*(a.z+b.z)));
}
}
extern "C" int instances11(const float* pred,float score,float radius,unsigned char* ids,float* attrs,int* areas){
    vector<Bin> bins(BW*BH);
    vector<Sample> pts;
    pts.reserve(5000);
    for(int i=0;i<N;i++){
        const float* p=pred+S*i;
        if(!(p[0]>score && p[3]>=1.f && p[3]<67.f))continue;
        float w=std::clamp(24.f*std::exp(p[14]),4.f,180.f);
        float h=std::clamp(18.f*std::exp(p[15]),4.f,124.f);
        Vote v{float(i%W)+w*p[12],float(i/W)+h*p[13],w,h,p[3]};
        if(!(v.x>=-14.f&&v.y>=-14.f&&v.x<W+14.f&&v.y<H+14.f))continue;
        int b=std::clamp(int(v.y/3.f),0,BH-1)*BW+std::clamp(int(v.x/3.f),0,BW-1);
        bins[b].add(v);
        pts.push_back({i,v,-1});
    }
    vector<int> order;
    for(int i=0;i<int(bins.size());i++)if(bins[i].count>=3)order.push_back(i);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return bins[a].count>bins[b].count;});
    vector<Vote> centers;
    for(int j:order){
        Vote v=bins[j].mean();
        if(bins[j].count<.22f*std::sqrt(v.w*v.h))continue;
        bool close=false;
        for(auto c:centers)if(dist(c,v)<radius*radius){close=true;break;}
        if(!close)centers.push_back(v);
        if(centers.size()==MAX_K)break;
    }
    int m=centers.size();
    for(int pass=0;pass<2;pass++){
        vector<Bin> next(m);
        for(auto& p:pts){
            int j=-1;float best=1.45f;
            for(int k=0;k<m;k++){
                Vote c=centers[k];
                float d=dist(c,p.v)+.18f*(sq((p.i%W-c.x)/(c.w+2))+sq((p.i/W-c.y)/(c.h+2)));
                if(d<best){best=d;j=k;}
            }
            p.group=j;
            if(j>=0)next[j].add(p.v);
        }
        for(int k=0;k<m;k++)if(next[k].count)centers[k]=next[k].mean();
    }
    int n=0;
    for(int j=0;j<m;j++){
        float a[11]={};int count=0;
        for(const auto& p:pts)if(p.group==j){
            const float* q=pred+p.i*S;
            for(int i=0;i<11;i++)a[i]+=q[i];
            count++;
        }
        if(count<std::max(7.f,.12f*centers[j].w*centers[j].h))continue;
        if(a[0]/count<score+.28f || a[3]/count>55.f)continue;
        areas[n]=count;
        for(int i=0;i<11;i++)attrs[n*11+i]=a[i]/count;
        ++n;
        for(const auto& p:pts)if(p.group==j)ids[p.i]=n;
    }
    return n;
}
