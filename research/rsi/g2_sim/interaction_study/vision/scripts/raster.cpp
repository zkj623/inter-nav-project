// Small approximate z-buffer for offline supervision only. Camera rays point along positive Z.
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void paint(float* p, const int* faces, int n, int* labels, float* zbuf, uint8_t* out, int W, int H){
    for (int i=0;i<n;i++){
        const float *a=p+3*faces[3*i], *b=p+3*faces[3*i+1], *c=p+3*faces[3*i+2];
        if (std::min({a[2],b[2],c[2]})<.010f) continue;
        float x0=std::min({a[0],b[0],c[0]}), x1=std::max({a[0],b[0],c[0]});
        float y0=std::min({a[1],b[1],c[1]}), y1=std::max({a[1],b[1],c[1]});
        if(x1<.5||y1<.5||x0>W-.5||y0>H-.5)continue;
        float bx=b[0]-a[0], by=b[1]-a[1], cx=c[0]-a[0], cy=c[1]-a[1];
        float det=bx*cy-by*cx;
        if(std::abs(det)<1.e-7f) continue;
        float inv=1.f/det,za=1.f/a[2],zb=1.f/b[2],zc=1.f/c[2];
        int xm=std::max(0,int(std::ceil(x0-.5f))),xM=std::min(W-1,int(std::floor(x1-.5f)));
        int ym=std::max(0,int(std::ceil(y0-.5f))),yM=std::min(H-1,int(std::floor(y1-.5f)));
        for(int y=ym;y<=yM;y++){
            float dy=y+.5f-a[1];
            for(int x=xm;x<=xM;x++){
                float dx=x+.5f-a[0];
                float v=(dx*cy-dy*cx)*inv, w=(dy*bx-dx*by)*inv, u=1.f-v-w;
                if(u<-.0001f||v<-.0001f||w<-.0001f)continue;
                float d=u*za+v*zb+w*zc;
                if(d>zbuf[y*W+x]){
                    zbuf[y*W+x]=d;
                    out[y*W+x]=labels[i];
                }
            }
        }
    }
}
