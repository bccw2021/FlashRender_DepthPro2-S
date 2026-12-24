// CPU instance proposals from local RGB-D observations. The compact 208 x 128
// tensors have fixed strides. Rows in tracks are x,y,z world coordinates in m,
// followed by smoothed world velocity, observed age, area and lateral probability.
#include <algorithm>
#include <cmath>
#include <vector>
#include <array>
#include <tuple>

namespace {
constexpr int W=208,H=128,N=W*H,cap=48;
struct Pt{float x,y,z;};
inline Pt plus(Pt a,Pt b,float factor=1){return {a.x+factor*b.x,a.y+factor*b.y,a.z+factor*b.z};}
inline Pt rotate(const float* m,Pt p){
    return {m[0]*p.x+m[1]*p.y+m[2]*p.z,m[4]*p.x+m[5]*p.y+m[6]*p.z,m[8]*p.x+m[9]*p.y+m[10]*p.z};
}
inline Pt local(const float* m,Pt p){
    return {m[0]*p.x+m[4]*p.y+m[8]*p.z,m[1]*p.x+m[5]*p.y+m[9]*p.z,m[2]*p.x+m[6]*p.y+m[10]*p.z};
}
struct Point{float prob,vx,vz,lateral,z,red,green,blue;};
struct Track{
    Pt pos,vel,color;
    float lateral,depth;
    int id,last,count,size;
};
struct Component{Track t;int first,end;};
struct Tracker{
    int next=1,frame=0;
    std::vector<Track> active;
    int seen[N],q[N];
    void step(const Point* src,const float* pose,float fx,float fy,float cx,float cy,
              float* velocity,int* labels,float* rows){
        std::fill_n(seen,N,0);
        std::vector<Component> parts;
        Pt origin={pose[3],pose[7],pose[11]};
        int end=0;
        auto eligible=[](Point a){return a.prob>.5f&&a.z>.8f&&a.z<80.f;};
        for(int i=0;i<N;i++){
            if(seen[i]||!eligible(src[i]))continue;
            int start=end;
            q[end++]=i;seen[i]=1;
            float u=0,v=0,xv=0,zv=0,lat=0,iz=0;
            Pt color={};
            for(int j=start;j<end;j++){
                int k=q[j],x=k%W,y=k/W;
                Point p=src[k];
                u+=x+.5f;v+=y+.5f;iz+=1/p.z;lat+=p.lateral;
                xv+=p.vx;zv+=p.vz;
                color=plus(color,{p.red,p.green,p.blue});
                auto visit=[&](int h){
                    if(seen[h]||!eligible(src[h]))return;
                    Point b=src[h];
                    if((p.lateral>.48f)!=(b.lateral>.48f))return;
                    if(std::abs(p.z-b.z)>.105f*std::min(p.z,b.z)+.16f)return;
                    seen[h]=1;q[end++]=h;
                };
                if(x>0)visit(k-1);
                if(x+1<W)visit(k+1);
                if(y>0)visit(k-W);
                if(y+1<H)visit(k+W);
            }
            int a=end-start;
            if(a<12)continue;
            float z=a/iz;
#ifndef V5_TRAINING
            // Row-major flood fill starts on the highest pixel of each component.
            // Reject isolated near-field patches entirely below the V4 ground gate.
            if((i/W+.5f-cy)/fy>.135f && z<10.f)continue;
#endif
            Pt pos=plus(origin,rotate(pose,{(u/a-cx)*z/fx,(v/a-cy)*z/fy,z}));
            Pt vel=rotate(pose,{lat/a>.5f?0.f:xv/a,0,lat/a>.5f?0.f:zv/a});
            Track t{pos,vel,plus({},color,1.f/a),lat/a,z,0,frame,1,a};
            parts.push_back({t,start,end});
        }
        std::sort(parts.begin(),parts.end(),[](const auto&a,const auto&b){return a.t.size>b.t.size;});
        if(parts.size()>cap)parts.resize(cap);
        std::vector<std::tuple<float,int,int>> scores;
        for(int i=0;i<(int)active.size();i++)for(int j=0;j<(int)parts.size();j++){
            const Track& a=active[i];const Track& b=parts[j].t;
            float dt=(frame-a.last)*.05f;
            Pt delta=local(pose,plus(b.pos,plus(a.pos,a.vel,dt),-1));
            float dx=std::abs(delta.x),dz=std::abs(delta.z),dy=std::abs(delta.y);
            if(dx>1.45f+dt*7||dz>1.4f+.27f*b.depth+dt*9||dy>1.4f)continue;
            Pt dc=plus(a.color,b.color,-1);
            float s=dx+.75f*dy+dz/(1+.13f*b.depth)+.36f*std::abs(std::log(float(a.size)/b.size))
                     +std::abs(dc.x)+std::abs(dc.y)+std::abs(dc.z)+1.1f*std::abs(a.lateral-b.lateral)+dt;
            if(s<3.35f)scores.emplace_back(s,i,j);
        }
        std::sort(scores.begin(),scores.end());
        std::vector<bool> matched(active.size(),false);
        for(auto [score,i,j]:scores){
            Track& b=parts[j].t;
            if(matched[i]||b.id)continue;
            Track& a=active[i];
            matched[i]=true;
            b.id=a.id;b.count=a.count+1;
            float dt=(frame-a.last)*.05f;
            Pt vel=local(pose,a.vel);
            Pt change=local(pose,plus(b.pos,a.pos,-1));
            bool lat=b.lateral>.5f;
            float vx=std::clamp(change.x/dt,lat?-13.f:-3.f,lat?13.f:3.f);
            float vz=std::clamp(change.z/dt,-5.f,20.f);
            float beta=lat?(a.count==1?.86f:.4f):.18f;
            float x=(1-beta)*vel.x+beta*vx;
            float z=lat?0.f:.63f*vel.z+.12f*vz+.25f*local(pose,b.vel).z;
            b.vel=rotate(pose,{x,0,z});
        }
        std::vector<Track> remain;
        for(int j=0;j<(int)parts.size();j++){
            auto& part=parts[j];Track& t=part.t;
            if(!t.id)t.id=next++;
            Pt v=local(pose,t.vel);
            for(int a=part.first;a<part.end;a++){
                int k=q[a];labels[k]=t.id;
                velocity[2*k]=v.x;velocity[2*k+1]=v.z;
            }
            float r[]={float(t.id),t.pos.x,t.pos.y,t.pos.z,t.vel.x,t.vel.y,t.vel.z,float(t.count),float(t.size),t.lateral};
            std::copy_n(r,10,rows+10*j);
            remain.push_back(t);
        }
        for(int i=0;i<(int)active.size();i++)if(!matched[i]&&frame-active[i].last<4)remain.push_back(active[i]);
        active.swap(remain);frame++;
    }
};
}
extern "C" void* init5(){return new Tracker();}
extern "C" void free5(void* t){delete static_cast<Tracker*>(t);}
extern "C" void tracks5(void* t,int n,float fx,float fy,float cx,float cy,const Point* src,
                          const float* poses,float* velocity,int* id,float* rows){
    for(int i=0;i<n;i++)
        static_cast<Tracker*>(t)->step(src+i*N,poses+i*16,fx,fy,cx,cy,velocity+i*N*2,id+i*N,rows+i*480);
}
