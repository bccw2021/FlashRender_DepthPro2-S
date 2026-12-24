// V6. Association in world space, bounded per-object RGB-D surfels, box priors.
#include <unordered_map>
#include <deque>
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
struct Sample{Pt offset,rgb;};
struct Patch{int frame;std::vector<Sample> points;};
struct Body{
    std::deque<Patch> history;
    int last=0;
    float width=0,height=0,length=0;
};
struct Tracker{
    std::unordered_map<int,Body> bodies;
    int next=1,frame=0;
    std::vector<Track> active;
    int seen[N],q[N];
    void step(const Point* src,const float* pose,float fx,float fy,float cx,float cy,
              float* velocity,int* labels,float* rows,float* features){
        std::fill_n(seen,N,0);
        std::vector<Component> parts;
        Pt origin={pose[3],pose[7],pose[11]};
        int end=0;
        auto eligible=[](Point a){return a.prob>.5f&&a.z>.8f&&a.z<80.f;};
        // Partition touching crossing silhouettes when two distinct depth bands
        // survive an area, separation and compactness test. No fixed distance.
        float split=0;
#ifndef V6_TRAINING
        std::vector<float> lateralDepth;
        for(int i=0;i<N;i++)if(eligible(src[i])&&src[i].lateral>.5f&&src[i].z<25.f)
            lateralDepth.push_back(1.f/src[i].z);
        if(lateralDepth.size()>160){
            float lo=.04f,hi=.24f;
            int a=0,b=0;
            for(int pass=0;pass<7;pass++){
                float q=(lo+hi)*.5f,l=0,h=0;
                a=b=0;
                for(float v:lateralDepth)if(v<q){l+=v;a++;}else{h+=v;b++;}
                if(!a||!b)break;
                lo=l/a;hi=h/b;
            }
            float gap=hi-lo,mid=.5f*(lo+hi);
            int between=0;
            for(float v:lateralDepth)between+=std::abs(v-mid)<.19f*gap;
            if(a>=65&&b>=65&&hi>1.26f*lo&&gap>.027f&&between<.7f*std::min(a,b))split=mid;
        }
#endif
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
                    if((p.lateral>.38f)!=(b.lateral>.38f))return;
                    if(split && p.lateral>.38f && (1.f/p.z>split)!=(1.f/b.z>split))return;
                    if(std::abs(p.z-b.z)>.145f*std::min(p.z,b.z)+.2f)return;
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

            // Row-major flood fill starts on the highest pixel of each component.
            // Reject isolated near-field patches entirely below the V4 ground gate.
            if((i/W+.5f-cy)/fy>.135f && z<10.f)continue;

            Pt pos=plus(origin,rotate(pose,{(u/a-cx)*z/fx,(v/a-cy)*z/fy,z}));
#ifdef V6_TRAINING
            Pt vel=rotate(pose,{xv/a,0,lat/a>.45f?0.f:zv/a});
#else
            Pt vel=rotate(pose,{lat/a>.45f?0.f:xv/a,0,lat/a>.45f?0.f:zv/a});
#endif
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
                     +std::abs(dc.x)+std::abs(dc.y)+std::abs(dc.z)+1.6f*std::abs(a.lateral-b.lateral)+dt;
            if(s<3.6f)scores.emplace_back(s,i,j);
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
#ifdef V6_TRAINING
            float beta=lat?(a.count==1?.54f:.24f):.16f;
            float x=(1-beta)*vel.x+beta*vx;
            if(lat)x=.82f*x+.18f*local(pose,b.vel).x;
#else
            float beta=lat?(a.count==1?.9f:.38f):.16f;
            float x=(1-beta)*vel.x+beta*vx;
#endif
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
            // Estimate visible extent, with a category prior for the occluded dimension.
            Body &body=bodies[t.id];
            bool side=t.lateral>.45f;
            float lo=1e5f,hi=-1e5f,top=1e5f,bottom=-1e5f;
            auto localPoint=[&](int k){
                float z=std::clamp(src[k].z,t.depth*.8f,t.depth*1.2f);
                return Pt{(k%W+.5f-cx)*z/fx,(k/W+.5f-cy)*z/fy,z};
            };
            for(int a=part.first;a<part.end;a++){
                Pt p=localPoint(q[a]);
                lo=std::min(lo,p.x);hi=std::max(hi,p.x);
                top=std::min(top,p.y);bottom=std::max(bottom,p.y);
            }
            float w=side?1.88f:std::clamp(hi-lo,1.55f,2.55f);
            float len=side?std::clamp(hi-lo,3.3f,6.2f):4.4f;
            float height=std::clamp(bottom-top,1.1f,3.4f);
            float gain=body.history.empty()?1.f:.18f;
            body.width+=gain*(w-body.width);
            body.height+=gain*(height-body.height);
            body.length+=gain*(len-body.length);
            body.last=frame;
            float yaw=std::atan2(pose[2],pose[10])+(side?(v.x>=0?1.5707963f:-1.5707963f):0.f);
            float conf=std::min(1.f,t.size/340.f)*std::min(1.f,(t.count+1)*.25f);
            // Local origin is the approximate box center. Store offsets in
            // world-aligned axes; the rigid motion model is translation only.
            Pt center=plus(t.pos,rotate(pose,{0,0,.42f*(side?body.width:body.length)}));
            int count=0;
            for(auto &patch:body.history)for(auto &point:patch.points){
                count++;
                Pt p=local(pose,plus(plus(center,point.offset),origin,-1));
                float d=.98480775f*p.z+.17364818f*(p.y+1.5f);
                if(d<1)continue;
                int u=int(cx+fx*p.x/d),r=int(cy+fy*(.98480775f*(p.y+1.5f)-.17364818f*p.z)/d);
                if(u<0||u>=W||r<0||r>=H)continue;
                float* f=features+5*(u+W*r);
                float strength=conf/(1+.26f*(frame-patch.frame));
                if(f[3]>5/d+.03f||(f[3]>5/d-.03f&&f[4]>=strength))continue;
                f[0]=point.rgb.x;f[1]=point.rgb.y;f[2]=point.rgb.z;
                f[3]=5/d;f[4]=strength;
            }
            if(t.size>=24 && t.depth<50){
                Patch patch{frame,{}};
                for(int a=part.first;a<part.end;a+=std::max(1,t.size/1600)){
                    int k=q[a];
                    Pt offset=plus(plus(origin,rotate(pose,localPoint(k))),center,-1);
                    patch.points.push_back({offset,{src[k].red,src[k].green,src[k].blue}});
                }
                body.history.push_back(std::move(patch));
                if(body.history.size()>4)body.history.pop_front();
            }
            float r[]={float(t.id),center.x,center.y,center.z,t.vel.x,t.vel.y,t.vel.z,float(t.count),float(t.size),t.lateral,
                       body.width,body.height,body.length,yaw,conf,float(count)};
            std::copy_n(r,16,rows+16*j);
            remain.push_back(t);
        }
        for(int i=0;i<(int)active.size();i++)if(!matched[i]&&frame-active[i].last<4)remain.push_back(active[i]);
        for(auto it=bodies.begin();it!=bodies.end();){
            if(frame-it->second.last>=4)it=bodies.erase(it);else ++it;
        }
        active.swap(remain);frame++;
    }
};
}
extern "C" void* init5(){return new Tracker();}
extern "C" void free5(void* t){delete static_cast<Tracker*>(t);}
extern "C" void tracks6(void* t,int n,float fx,float fy,float cx,float cy,const Point* src,
                          const float* poses,float* velocity,int* id,float* rows,float* features){
    for(int i=0;i<n;i++)
        static_cast<Tracker*>(t)->step(src+i*N,poses+i*16,fx,fy,cx,cy,velocity+i*N*2,id+i*N,rows+i*768,features+i*N*5);
}

