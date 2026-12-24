// Additional calibrated scenes. Reuse v1's camera and ray/box intersections.
#include "streets.cpp"

extern "C" void avenue(int w,int h,float f,int seed,float seconds,float speed,float up,
                       float pitch,uint8_t *rgb,float *depth
#ifdef V4_LABELS
                       ,uint8_t *labels,int8_t *velocity
#endif
                       ){
    std::mt19937 rng(seed);
    auto r=[&](float a,float b){return a+(b-a)*std::generate_canonical<float,24>(rng);};
    Camera cam(w,h,f,1.45f+up,pitch,r(-.45,.45),speed*seconds);
#ifdef V4_LABELS
    cam.labels=labels;
    cam.velocity=velocity;
#endif
    float cross=r(16,54), asphalt=r(.68,1.25);
    bool trees=r(0,1)<.72, sunset=seed%4==1, overcast=seed%4==2, evening=seed%4==3;
    float intensity=evening?.44f:(overcast?.85f:1.f);
    float exposure=r(.82,1.19)*intensity;
    float fog=r(.0008,.006)*(overcast?2:1);
    RGB sky=evening?RGB{64,78,134}:sunset?RGB{238,164,113}:overcast?RGB{185,199,204}:RGB{93,163,222};
    RGB mist=sunset?RGB{246,203,147}:RGB{188,204,213};
    cam.ground(asphalt,cross);
    for(int s:{-1,1}){
        for(float z=-5;z<128;z+=11){
            float ht=r(4,23),lum=r(80,214),a=r(.7,1.2),b=r(.66,1.12);
            float sw=r(7,10);
            cam.box(s*14,0,z,9,ht,sw,{lum,lum*a,lum*b},true);
            cam.box(s*14,ht,z,9.5,.2,sw+.2,{98,98,109});
            cam.box(s*9.45,2.8,z,.8,.28,sw*.81,{r(30,230),r(60,196),106});
            cam.box(s*9.42,.06,z,.22,2.61,sw*.83,{55,78,96},true);
            for(int j=-1;j<=1;j++)
                cam.box(s*9.26,0,z+j*sw*.38,.3,3,.2,{160,164,158});
            cam.box(s*6.04,0,z,.25,.13,11,{161,156,145});
            if(trees && r(0,1)>.15){
                cam.box(s*7.8,0,z,.33,3.3,.3,{75,59,51});
                for(int q=0;q<12;q++){
                    float x=s*7.8+r(-.8,.8),y=r(1.94,4.32),d=z+r(-.8,.8),g=r(53,138);
                    cam.box(x,y,d,1.6,1.7,1.7,{g*.55f,g,g*.52f});
                }
            }
            cam.box(s*6.5,0,z+3,.13,6,.13,{78,79,81});
            cam.box(s*5.31,5.9,z+3,2.4,.1,.16,{68,75,76});
            cam.box(s*4.24,5.7,z+3,.85,.2,.45,evening?RGB{555,498,271}:RGB{208,215,196});
            if(r(0,1)<.52){
                float x=s*7.13,d=z+2+r(-.5,.5)+seconds*r(-1,1);
                RGB coat={r(65,173),r(55,169),r(67,174)};
                cam.box(x,.7,d,.48,.77,.3,coat);
                cam.box(x-.12,0,d,.15,.74,.17,{37,48,75});
                cam.box(x+.12,0,d,.15,.74,.17,{37,48,75});
                cam.box(x,1.47,d,.24,.25,.25,{185,139,103});
            }
        }
    }
    cam.box(5.72,0,cross,.21,5.8,.21,{71,71,72});
    cam.box(.8,5.63,cross,10,.14,.17,{78,80,85});
    for(int lane:{-1,0,1}){
        float x=3.6f*lane;
#ifdef V4_LABELS
        cam.kind=1;
        cam.vx=cam.vz=0;
#endif
        cam.box(x,4.45,cross,.52,1.21,.54,{33,42,41});
        bool go=seed%3!=1;
        cam.box(x,go?4.57:5.18,cross-.31,.25,.26,.12,go?RGB{38,406,185}:RGB{476,62,29});
        float traffic=r(1,14);
        int j=0;
        for(float d=r(9.4,20);d<113;d+=r(13,26),j++){
            float z=d+traffic*seconds;
#ifdef V4_LABELS
            // Preserve the original draw order and expression; track phase on a copy.
            auto probe=rng;
            std::generate_canonical<float,24>(probe);
            float phase=-2.f+4.f*std::generate_canonical<float,24>(probe);
            cam.kind=3;
            cam.vx=.69f*std::cos(seconds*1.5f+phase);
            cam.vz=traffic;
#endif
            float cx=x+r(-.41,.41)+.46*std::sin(seconds*1.5f+r(-2,2));
            const RGB palette[]={{178,39,36},{49,82,113},{194,206,213},{92,107,88},{227,211,157},{136,65,48},{66,66,67}};
            RGB c=palette[rng()%7];
            if((rng()%5)==0){
                cam.box(cx,.02,z,2.63,.03,6.96,{40,40,44});
                cam.box(cx,.22,z,2.36,1.98,6.64,c);
                cam.box(cx,.85,z-.28,2.35,2.21,5.95,{202,207,199});
                cam.box(cx,1.36,z+.42,2.42,.73,5.29,{50,75,97});
                cam.box(cx,2.58,z-.3,1.24,.22,3.24,{143,143,146});
                for(int q:{-1,1}){
                    cam.box(cx+q*.94,.5,z-3.34,.37,.28,.08,{399,35,35});
                    cam.box(cx+q*.87,0,z-1.87,.37,.65,.69,{31,34,36});
                }
            }else{
                float scale=r(.85,1.32);
                cam.car(cx,z,scale,c);
                for(int q:{-1,1}){
                    cam.box(cx+q*.75,.25+.77*scale,z-.61,.13,.49*scale,.14,c);
                    if(evening)cam.box(cx+.7*q,.24+.48*scale,z-2.155,.39,.16,.06,{511,55,75});
                }
            }
        }
    }
    for(int i=0;i<w*h;i++){
        float d=cam.depth[i], x=i%w, y=i/w;
        depth[i]=d;
        float v=(y+.5f-h*.5f)/f, slope=v*cam.c+cam.s;
        float X=cam.dx+(x+.5f-w*.5f)*d/f, Z=cam.dz+d*(cam.c-v*cam.s);
        float light=1.f;
        if(d<300 && slope>0 && fabsf(cam.eye-slope*d)<.04 && !overcast){
            // Alternating building and foliage shadows fixed in world coordinates.
            light-=.27f*clip((fract((Z+.48f*X+seed%5)/17)-.38f)*16)*clip((X+7)*.14f);
        }
        float k=clip((d-6)*fog);
        RGB color=cam.color[i]*((1-k)*light)+mist*k;
        if(d>1e4){
            float t=clip(-slope*2.85f);
            color=sky*t+mist*(1-t);
        }
        if(sunset){color.r*=1.1;color.b*=.82;}
        int q=3*i;
        for(float a:{color.r,color.g,color.b})rgb[q++]=uint8_t(std::clamp(a*exposure,0.f,255.f));
    }
}
