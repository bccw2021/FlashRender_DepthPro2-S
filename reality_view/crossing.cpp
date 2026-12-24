// A laterally travelling vehicle inserted in front of the existing simulated scene.
// Render it in its own depth buffer so we can score the foreground separately.
#include "streets.cpp"
extern "C" void crossing(int w,int h,float f,int seed,float seconds,float speed,float up,
                         float pitch,float center,float velocity,float distance,
                         uint8_t *rgb,float *depth,uint8_t *car) {
    std::mt19937 rng(seed);
    auto r=[&](float a,float b){return a+(b-a)*std::generate_canonical<float,24>(rng);};
    Camera q(w,h,f,1.45f+up,pitch,r(-.45,.45),speed*seconds);
    float sign=velocity>0?1:-1;
    float x=center+velocity*seconds,z=distance;
    float h0=r(.81,1.20), l=r(.83,1.18);
    const RGB palette[]={{22,31,48},{226,225,214},{102,120,141},{151,56,41},{44,49,51},{33,59,87},{125,121,102},{214,163,70}};
    RGB paint=palette[(seed/3)%8], tire={20,22,24},glass={52,74,92};
    bool pickup=seed%3==0,van=seed%3==1;
    auto box=[&](float a,float b,float c,float dx,float dy,float dz,RGB color){
        q.box(x+sign*a*l,b*h0,z+c,dx*l,dy*h0,dz,color);
    };
    for(float s:{-1.f,1.f}){
        for(float t:{-1.f,1.f}){
            box(1.51*s,0,.81*t,.59,.64,.29,tire);
            box(1.51*s,.11,.81*t,.36,.37,.31,{102,104,102});
        }
        box(2.24*s,.58,0,.13,.19,1.77,s<0?RGB{226,26,36}:RGB{240,239,209});
    }
    box(0,.25,0,4.5,.73,1.87,paint);
    float cab=pickup?.51f:(van?-.25f:-.04f),len=pickup?1.98f:(van?3.92f:2.76f);
    float top=van?2.01:1.47;
    box(cab,.98,0,len,top-.98,1.69,glass);
    box(cab,top,0,len+.04,.09,1.78,paint);
    for(float s:{-1.f,1.f})
        box(cab+.48*len*s,.98,0,.15,top-.98,1.75,paint);
    box(cab,.94,0,.085,top-.94,1.78,paint);
    box(cab-.2,.82,-.94,.28,.055,.026,{166,175,169});
    if(pickup){
        box(-1.29,.98,0,1.56,.09,1.82,tire);
        for(float t:{-1.f,1.f})box(-1.29,.98,t*.87,1.75,.16,.10,paint);
    }
    if(van)box(-1.36,.95,0,1.62,1.11,1.82,paint);
    float exposure=(seed%4==3?.43f:seed%4==2?.84f:1.f)*r(.87,1.12);
    for(int i=0;i<w*h;i++){
        car[i]=q.depth[i]<depth[i] && q.depth[i]<100;
        if(!car[i])continue;
        depth[i]=q.depth[i];
        RGB out=q.color[i]*exposure;
        int j=3*i;
        for(float a:{out.r,out.g,out.b})rgb[j++]=uint8_t(std::clamp(a,0.f,255.f));
    }
}
