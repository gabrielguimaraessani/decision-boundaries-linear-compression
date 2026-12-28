// One sample at a time. Native float32 arrays in row-major order.
// The deployment file concatenates (W1,b1),(P,q,U,C,b) or (W2,b2,W3,b3),(W4,b4).
#include <cstdint>
#include <algorithm>
#include <cassert>
#include <cmath>
using F=float;
template<int J,int K,bool positive>
inline const F* maplayer(const F*data,const F* x,F* __restrict__ out){
    const F*b=data+J*K;
    for(int k=0;k<K;k++)out[k]=b[k];
    for(int j=0;j<J;j++){
        #pragma omp simd
        for(int k=0;k<K;k++)out[k]+=x[j]*data[j*K+k];
    }
    if constexpr(positive)for(int k=0;k<K;k++)out[k]=std::max(out[k],0.f);
    return b+K;
}
template<int K,int G>
__attribute__((noinline)) uint8_t predict(const F* data,const F*x) {
    alignas(64) F h[128],z[K],f[128],logits[10];
    data=maplayer<64,128,true>(data,x,h);
    data=maplayer<128,K,(G==0 || G==5)>(data,h,z);
    if constexpr(G==0 || G==1 || G==5){
        data=maplayer<K,128,true>(data,z,f);
    }else{
        const F*V=data+K*128;const F*b=V+K*128;
        for(int k=0;k<128;k++)f[k]=b[k];
        for(int j=0;j<K;j++){
            F w=z[j],t=w*w;
            if constexpr(G==3)t=1.f-1.f/(1.f+t);
            if constexpr(G==4)t=std::abs(w);
            #pragma omp simd
            for(int k=0;k<128;k++){
                f[k]+=w*data[j*128+k];
                f[k]+=t*V[j*128+k];
            }
        }
        for(int k=0;k<128;k++)f[k]=std::max(f[k],0.f);
        data=b+128;
    }
    maplayer<128,10,false>(data,f,logits);
    int a=0;for(int k=1;k<10;k++)if(logits[k]>logits[a])a=k;
    return uint8_t(a);
}
template<int K,int G> void loop(const F*m,const F*x,uint8_t*z,int n,int reps){
    for(int r=0;r<reps;r++)for(int t=0;t<n;t++)z[t]=predict<K,G>(m,x+64*t);
}
template<int R> void dispatch(int g,const F*m,const F*x,uint8_t*z,int n,int reps){
    switch(g){
        case 1:loop<3*R/2,1>(m,x,z,n,reps);break;
        case 2:loop<R,2>(m,x,z,n,reps);break;
        case 3:loop<R,3>(m,x,z,n,reps);break;
        case 4:loop<R,4>(m,x,z,n,reps);break;
        case 5:loop<3*R/2,5>(m,x,z,n,reps);break;
        default:assert(false);
    }
}
// g=0 dense baseline with width k. g=1..5 uses budget k.
extern "C" void classify(int g,int k,const F*m,const F*x,uint8_t*z,int n,int reps){
    if(g==0){
        if(k==256)loop<256,0>(m,x,z,n,reps);
        else if(k==512)loop<512,0>(m,x,z,n,reps);
        else if(k==1024)loop<1024,0>(m,x,z,n,reps);
        else assert(false);
    }else{
        if(k==12)dispatch<12>(g,m,x,z,n,reps);
        else if(k==24)dispatch<24>(g,m,x,z,n,reps);
        else if(k==48)dispatch<48>(g,m,x,z,n,reps);
        else assert(false);
    }
}
