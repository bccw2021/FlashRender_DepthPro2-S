// A longitudinal foreground vehicle, including side-lane passes.
#include "streets.cpp"
extern "C" void follow(int w,int h,float f,int seed,float seconds,float speed,float up,
                       float pitch,float center,float vx,float distance,float vz,
                       uint8_t *rgb,float *depth,uint8_t *car) {
    std::mt19937 rng(seed);
    auto r=[&](float a,float b){return a+(b-a)*std::generate_canonical<float,24>(rng);};
    Camera cam(w,h,f,1.45f+up,pitch,r(-.45,.45),speed*seconds);
    const RGB paint[]={{22,33,50},{203,201,197},{127,129,152},{162,51,47},
                       {46,51,45},{45,74,93},{118,115,100},{224,164,70}};
    cam.car(center+vx*seconds,distance+vz*seconds,r(.82,1.39),paint[(seed/5)%8]);
    float light=(seed%4==3?.43f:seed%4==2?.84f:1.f)*r(.87,1.12);
    for(int i=0;i<w*h;i++){
        car[i]=cam.depth[i]<depth[i] && cam.depth[i]<100;
        if(!car[i])continue;
        depth[i]=cam.depth[i];
        RGB c=cam.color[i]*light;
        int j=3*i;
        for(float a:{c.r,c.g,c.b})rgb[j++]=uint8_t(std::clamp(a,0.f,255.f));
    }
}
