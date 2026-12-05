#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>

#define D_DIM 64
#define CHUNK_SZ 16
#define PAGE_CHUNKS 16
#define PAGE_SZ 256

static inline double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec*1e-6; }
static inline uint64_t splitmix64(uint64_t *x){ uint64_t z=(*x+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }
static inline float rand_uniform(uint64_t *s){ return (float)((splitmix64(s)>>40)*(1.0/16777216.0)); }
static inline float rand_normal(uint64_t *s){ float u1=rand_uniform(s); if(u1<1e-7f)u1=1e-7f; return sqrtf(-2.0f*logf(u1))*cosf(6.283185307f*rand_uniform(s)); }
static void *aligned_alloc64(size_t b){ void *p=NULL; if(posix_memalign(&p,64,b)!=0)return NULL; memset(p,0,b); return p; }
static inline int8_t clamp_i8(int v){ return v<-127?-127:(v>127?127:(int8_t)v); }

static inline float avx2_hsum_ps(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi); __m128 shuf=_mm_movehdup_ps(lo), sums=_mm_add_ps(lo,shuf);
    shuf=_mm_movehl_ps(shuf,sums); return _mm_cvtss_f32(_mm_add_ss(sums,shuf));
}
static inline int32_t avx2_hsum_epi32(__m256i v){
    __m128i lo=_mm256_castsi256_si128(v), hi=_mm256_extracti128_si256(v,1);
    lo=_mm_add_epi32(lo,hi); lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(1,0,3,2)));
    lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(2,3,0,1))); return _mm_cvtsi128_si32(lo);
}
static inline float dot64_fp32(const float *a, const float *b){
    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
    for(int d=0;d<64;d+=16){
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(a+d),_mm256_loadu_ps(b+d),a0);
        a1=_mm256_fmadd_ps(_mm256_loadu_ps(a+d+8),_mm256_loadu_ps(b+d+8),a1);
    }
    return avx2_hsum_ps(_mm256_add_ps(a0,a1));
}
static inline int32_t avx2_box_ub_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const __m256i n0,const __m256i n1,const int8_t *L,const int8_t *U){
    __m256i l0=_mm256_load_si256((const __m256i*)L), u0=_mm256_load_si256((const __m256i*)U), b0=_mm256_blendv_epi8(u0,l0,n0);
    __m256i l1=_mm256_load_si256((const __m256i*)(L+32)), u1=_mm256_load_si256((const __m256i*)(U+32)), b1=_mm256_blendv_epi8(u1,l1,n1);
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1,1))));
    return avx2_hsum_epi32(acc);
}
static inline int32_t avx2_i8_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i k0=_mm256_loadu_si256((const __m256i*)k), k1=_mm256_loadu_si256((const __m256i*)(k+32));
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1))));
    return avx2_hsum_epi32(acc);
}
static inline __m128i avx2_i8_dot4(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i a0,a1,a2,a3;
    { __m256i k0=_mm256_load_si256((const __m256i*)(k)), k1=_mm256_load_si256((const __m256i*)(k+32));
      a0=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+64)), k1=_mm256_load_si256((const __m256i*)(k+96));
      a1=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+128)), k1=_mm256_load_si256((const __m256i*)(k+160));
      a2=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+192)), k1=_mm256_load_si256((const __m256i*)(k+224));
      a3=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    __m256i h01=_mm256_hadd_epi32(a0,a1), h23=_mm256_hadd_epi32(a2,a3), h=_mm256_hadd_epi32(h01,h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h,1));
}
static inline __m256 fast_exp256_ps(__m256 x){
    x=_mm256_max_ps(x,_mm256_set1_ps(-87.0f));
    const __m256 log2e=_mm256_set1_ps(1.44269504088896341f), c1=_mm256_set1_ps(0.693359375f), c2=_mm256_set1_ps(-2.12194440e-4f);
    __m256 fx=_mm256_round_ps(_mm256_mul_ps(x,log2e),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    x=_mm256_fnmadd_ps(fx,c2,_mm256_fnmadd_ps(fx,c1,x));
    __m256 y=_mm256_set1_ps(1.9875691500E-4f);
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.3981999507E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(8.3334519073E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(4.1665795894E-2f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.6666665459E-1f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(5.0000001201E-1f));
    y=_mm256_fmadd_ps(y,_mm256_mul_ps(x,x),x);
    y=_mm256_add_ps(y,_mm256_set1_ps(1.0f));
    __m256i emm0=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx),_mm256_set1_epi32(127)),23);
    return _mm256_mul_ps(y,_mm256_castsi256_ps(emm0));
}
static inline void avx2_accum_i8(float *acc,const int8_t *v,float sw_f){
    __m256 sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_loadu_ps(acc+d)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_loadu_ps(acc+d+8)));
    }
}
static inline void avx2_scale_accum_i8(float *acc,float al_f,const int8_t *v,float sw_f){
    __m256 al=_mm256_set1_ps(al_f), sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d),al)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d+8),al)));
    }
}

typedef struct { int16_t q_i16[D_DIM]; float qs, q_l2, q_l1_err; __m256i q0,q1,q2,q3,neg_lo,neg_hi; } PreparedQ;
static void prepare_q(const float *Q, PreparedQ *pq){
    float amax=1e-12f, n2=0; for(int d=0;d<D_DIM;d++){float a=fabsf(Q[d]); if(a>amax)amax=a; n2+=Q[d]*Q[d];}
    pq->q_l2=sqrtf(n2); float qs=amax/32767.0f, inv=32767.0f/amax, l1=0; int8_t nb[64];
    for(int d=0;d<D_DIM;d++){int v=(int)lrintf(Q[d]*inv); if(v>32767)v=32767; if(v<-32767)v=-32767; pq->q_i16[d]=(int16_t)v; nb[d]=(v<0)?-1:0; l1+=fabsf(Q[d]-v*qs);}
    pq->qs=qs; pq->q_l1_err=l1;
    pq->q0=_mm256_loadu_si256((const __m256i*)pq->q_i16); pq->q1=_mm256_loadu_si256((const __m256i*)(pq->q_i16+16));
    pq->q2=_mm256_loadu_si256((const __m256i*)(pq->q_i16+32)); pq->q3=_mm256_loadu_si256((const __m256i*)(pq->q_i16+48));
    pq->neg_lo=_mm256_loadu_si256((const __m256i*)nb); pq->neg_hi=_mm256_loadu_si256((const __m256i*)(nb+32));
}


typedef struct __attribute__((aligned(64))) {
    int8_t L_q[64], U_q[64], k_mean_i8[64], v_mean_i8[64];
    float scale, k_sc, v_sc, radius;
} XPv4SuperPage;

typedef struct {
    int T, M2, P;
    XPv4SuperPage *pages;
    int8_t *C_L_q, *C_U_q, *k_l2_i8, *v_l2_i8, *k_i8, *v_i8;
    float *C_scale, *k_l2_sc, *v_l2_sc, *C_radius, *k_sc, *v_sc;
    int *orig_id;
} XPv4Sorted;

/* XENO-SORT: 20-bit Gray-coded SimHash radix permutation in O(N). */
static double xeno_hilbert_sort(int N, float *K, float *V, int *orig_id){
    double t0 = now_ms();
    float H[20][64];
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for(int b=0;b<20;b++) for(int d=0;d<64;d++) H[b][d] = (splitmix64(&rng) & 1) ? 1.0f : -1.0f;

    uint32_t *keys = aligned_alloc64((size_t)N * 4);
    int *perm = aligned_alloc64((size_t)N * 4);

    #pragma omp parallel for schedule(static)
    for(int t=0;t<N;t++){
        const float *kt = &K[t*64];
        uint32_t code = 0;
        for(int b=0;b<20;b++){
            float dot = dot64_fp32(H[b], kt);
            if(dot >= 0.0f) code |= (1u << (19 - b));
        }
        keys[t] = code ^ (code >> 1);
        perm[t] = t;
    }

    uint32_t *keys2 = aligned_alloc64((size_t)N * 4);
    int *perm2 = aligned_alloc64((size_t)N * 4);
    size_t cnt[1024];

    memset(cnt, 0, sizeof(cnt));
    for(int t=0;t<N;t++) cnt[keys[t] & 1023u]++;
    size_t pos = 0; for(int i=0;i<1024;i++){ size_t c=cnt[i]; cnt[i]=pos; pos+=c; }
    for(int t=0;t<N;t++){ uint32_t k=keys[t]; size_t dst=cnt[k & 1023u]++; keys2[dst]=k; perm2[dst]=perm[t]; }

    memset(cnt, 0, sizeof(cnt));
    for(int t=0;t<N;t++) cnt[(keys2[t] >> 10) & 1023u]++;
    pos = 0; for(int i=0;i<1024;i++){ size_t c=cnt[i]; cnt[i]=pos; pos+=c; }
    for(int t=0;t<N;t++){ uint32_t k=keys2[t]; size_t dst=cnt[(k >> 10) & 1023u]++; keys[dst]=k; perm[dst]=perm2[t]; }

    float *K_new = aligned_alloc64((size_t)N*64*4), *V_new = aligned_alloc64((size_t)N*64*4);
    int *new_orig = aligned_alloc64((size_t)N*4);
    #pragma omp parallel for schedule(static)
    for(int t=0;t<N;t++){
        int src = perm[t];
        memcpy(&K_new[t*64], &K[src*64], 256);
        memcpy(&V_new[t*64], &V[src*64], 256);
        new_orig[t] = orig_id[src];
    }
    memcpy(K, K_new, (size_t)N*64*4);
    memcpy(V, V_new, (size_t)N*64*4);
    memcpy(orig_id, new_orig, (size_t)N*4);

    free(keys); free(perm); free(keys2); free(perm2); free(K_new); free(V_new); free(new_orig);
    return now_ms() - t0;
}

static XPv4Sorted build_xpv4_from(const float *K, const float *V, const int *orig_id, int T, double *out_mean_crad){
    XPv4Sorted xp; xp.T=T; xp.M2=T/16; xp.P=T/256;
    xp.pages=aligned_alloc64((size_t)xp.P*sizeof(XPv4SuperPage));
    xp.C_L_q=aligned_alloc64((size_t)xp.M2*64); xp.C_U_q=aligned_alloc64((size_t)xp.M2*64); xp.C_scale=aligned_alloc64((size_t)xp.M2*4);
    xp.k_l2_i8=aligned_alloc64((size_t)xp.M2*64); xp.v_l2_i8=aligned_alloc64((size_t)xp.M2*64);
    xp.k_l2_sc=aligned_alloc64((size_t)xp.M2*4); xp.v_l2_sc=aligned_alloc64((size_t)xp.M2*4); xp.C_radius=aligned_alloc64((size_t)xp.M2*4);
    xp.k_i8=aligned_alloc64((size_t)T*64); xp.v_i8=aligned_alloc64((size_t)T*64);
    xp.k_sc=aligned_alloc64((size_t)xp.M2*4); xp.v_sc=aligned_alloc64((size_t)xp.M2*4);
    xp.orig_id=aligned_alloc64((size_t)T*4); memcpy(xp.orig_id, orig_id, (size_t)T*4);

    double rad_sum = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:rad_sum)
    for(int p=0;p<xp.P;p++){
        float pm[64],pM[64],pkm[64]={0},pvm[64]={0}; for(int d=0;d<64;d++){pm[d]=1e30f;pM[d]=-1e30f;}
        for(int pc=0;pc<16;pc++){
            int g=p*16+pc; float cm[64],cM[64],sk[64]={0},sv[64]={0},va=1e-12f;
            for(int d=0;d<64;d++){cm[d]=1e30f;cM[d]=-1e30f;}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++){float kv=K[t*64+d],vv=V[t*64+d];if(kv<cm[d])cm[d]=kv;if(kv>cM[d])cM[d]=kv;if(fabsf(vv)>va)va=fabsf(vv);sk[d]+=kv;sv[d]+=vv;}}
            float ca=1e-12f;for(int d=0;d<64;d++){if(cm[d]<pm[d])pm[d]=cm[d];if(cM[d]>pM[d])pM[d]=cM[d];float a=fabsf(cm[d])>fabsf(cM[d])?fabsf(cm[d]):fabsf(cM[d]);if(a>ca)ca=a;}
            float csc=ca/127.0f,ic=127.0f/ca,vsc=va/127.0f,iv=127.0f/va;
            xp.C_scale[g]=csc; xp.k_sc[g]=csc; xp.v_sc[g]=vsc;
            for(int d=0;d<64;d++){xp.C_L_q[g*64+d]=clamp_i8((int)floorf(cm[d]*ic));xp.C_U_q[g*64+d]=clamp_i8((int)ceilf(cM[d]*ic));}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++){xp.k_i8[t*64+d]=clamp_i8((int)lrintf(K[t*64+d]*ic));xp.v_i8[t*64+d]=clamp_i8((int)lrintf(V[t*64+d]*iv));}}
            float ka=1e-12f,va2=1e-12f;for(int d=0;d<64;d++){sk[d]*=0.0625f;sv[d]*=0.0625f;pkm[d]+=sk[d];pvm[d]+=sv[d];if(fabsf(sk[d])>ka)ka=fabsf(sk[d]);if(fabsf(sv[d])>va2)va2=fabsf(sv[d]);}
            float k2=ka/127.0f,v2=va2/127.0f,ik2=127.0f/ka,iv2=127.0f/va2,qm[64]; xp.k_l2_sc[g]=k2; xp.v_l2_sc[g]=v2;
            for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(sk[d]*ik2));xp.k_l2_i8[g*64+d]=qv;qm[d]=qv*k2;xp.v_l2_i8[g*64+d]=clamp_i8((int)lrintf(sv[d]*iv2));}
            float mr=0;for(int i=0;i<16;i++){int t=g*16+i;float r=0;for(int d=0;d<64;d++){float df=K[t*64+d]-qm[d];r+=df*df;}if(r>mr)mr=r;} xp.C_radius[g]=sqrtf(mr);
            rad_sum += xp.C_radius[g];
        }
        XPv4SuperPage *sp=&xp.pages[p];
        float pa=1e-12f;for(int d=0;d<64;d++){float a=fabsf(pm[d])>fabsf(pM[d])?fabsf(pm[d]):fabsf(pM[d]);if(a>pa)pa=a;}
        float psc=pa/127.0f,ip=127.0f/pa; sp->scale=psc;
        for(int d=0;d<64;d++){sp->L_q[d]=clamp_i8((int)floorf(pm[d]*ip));sp->U_q[d]=clamp_i8((int)ceilf(pM[d]*ip));}
        float pka=1e-12f,pva=1e-12f;for(int d=0;d<64;d++){pkm[d]*=0.0625f;pvm[d]*=0.0625f;if(fabsf(pkm[d])>pka)pka=fabsf(pkm[d]);if(fabsf(pvm[d])>pva)pva=fabsf(pvm[d]);}
        float pksc=pka/127.0f,pvsc=pva/127.0f,ipk=127.0f/pka,ipv=127.0f/pva,pqm[64]; sp->k_sc=pksc; sp->v_sc=pvsc;
        for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(pkm[d]*ipk));sp->k_mean_i8[d]=qv;pqm[d]=qv*pksc;sp->v_mean_i8[d]=clamp_i8((int)lrintf(pvm[d]*ipv));}
        float mr=0;for(int i=0;i<256;i++){int t=p*256+i;float r=0;for(int d=0;d<64;d++){float df=K[t*64+d]-pqm[d];r+=df*df;}if(r>mr)mr=r;} sp->radius=sqrtf(mr);
    }
    *out_mean_crad = rad_sum / xp.M2;
    return xp;
}
static void free_xp(XPv4Sorted *xp){
    free(xp->pages); free(xp->C_L_q); free(xp->C_U_q); free(xp->C_scale);
    free(xp->k_l2_i8); free(xp->v_l2_i8); free(xp->k_l2_sc); free(xp->v_l2_sc); free(xp->C_radius);
    free(xp->k_i8); free(xp->v_i8); free(xp->k_sc); free(xp->v_sc); free(xp->orig_id);
}

static void decode_xp(const XPv4Sorted *xp, const float *Q, float delta_cut, float *out, int *out_orig_arg, int *out_ck){
    PreparedQ pq; prepare_q(Q, &pq);
    const float base_mult=pq.qs*0.125f, q_err_slack=pq.q_l1_err*127.0f*0.125f, q_ball_mult=pq.q_l2*0.125f;
    const float ln16=2.772588722f, ln256=5.545177444f;
    int P=xp->P, mt=omp_get_max_threads();
    float *page_ub=alloca((size_t)P*4), *page_l3=alloca((size_t)P*4);
    int *tti=alloca((size_t)mt*8*4); float *ttv=alloca((size_t)mt*8*4);
    float *tm=alloca((size_t)mt*4), *tl0m=alloca((size_t)mt*4); double *tl=alloca((size_t)mt*8); int *tl0a=alloca((size_t)mt*4);
    float *tacc=aligned_alloc64((size_t)mt*256);
    float m_best=-1e30f, thresh=0, thresh_l2=0, thresh_zero=0; int arg_best=0, ck=0;

    #pragma omp parallel reduction(+:ck)
    {
        int tid=omp_get_thread_num(), nthr=omp_get_num_threads();
        int *li=&tti[tid*8]; float *lv=&ttv[tid*8]; for(int k=0;k<8;k++){li[k]=0;lv[k]=-1e30f;}
        #pragma omp for schedule(static) nowait
        for(int p=0;p<P;p++){
            const XPv4SuperPage *sp=&xp->pages[p]; float psc=sp->scale;
            float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,sp->L_q,sp->U_q)*base_mult*psc+q_err_slack*psc;
            float l3_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,sp->k_mean_i8)*base_mult*sp->k_sc;
            page_l3[p]=l3_s;
            float ub_ball=l3_s+q_err_slack*sp->k_sc+q_ball_mult*sp->radius;
            float ub=(ub_box<ub_ball)?ub_box:ub_ball; page_ub[p]=ub;
            if(ub>lv[7]){int pos=7;while(pos>0&&ub>lv[pos-1]){lv[pos]=lv[pos-1];li[pos]=li[pos-1];pos--;}lv[pos]=ub;li[pos]=p;}
        }
        #pragma omp barrier
        #pragma omp single
        {
            int t8[8]={0}; float v8[8]; for(int k=0;k<8;k++)v8[k]=-1e30f;
            for(int t=0;t<nthr;t++)for(int k=0;k<8;k++){float u=ttv[t*8+k];int id=tti[t*8+k];if(u>v8[7]){int pos=7;while(pos>0&&u>v8[pos-1]){v8[pos]=v8[pos-1];t8[pos]=t8[pos-1];pos--;}v8[pos]=u;t8[pos]=id;}}
            for(int i=0;i<8;i++){int p=t8[i];if(p>=P)continue;for(int pc=0;pc<16;pc++){int g=p*16+pc;float csc=xp->C_scale[g];
                float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,&xp->C_L_q[g*64],&xp->C_U_q[g*64])*base_mult*csc+q_err_slack*csc;
                float l2_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&xp->k_l2_i8[g*64])*base_mult*xp->k_l2_sc[g];
                if((ub_box<l2_s+q_err_slack*xp->k_l2_sc[g]+q_ball_mult*xp->C_radius[g]?ub_box:l2_s+q_err_slack*xp->k_l2_sc[g]+q_ball_mult*xp->C_radius[g])<m_best-delta_cut)continue;
                for(int j=0;j<16;j++){int t=g*16+j;float s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&xp->k_i8[t*64])*base_mult*csc;if(s>m_best){m_best=s;arg_best=t;}}}}
            thresh=m_best-delta_cut; thresh_l2=m_best-(delta_cut+7.0f); thresh_zero=m_best-21.0f;
        }
        float m=-1e30f, l0m=-1e30f; double l=0; int l0a=0; float acc[64]={0};
        #pragma omp for schedule(dynamic,32) nowait
        for(int p=0;p<P;p++){
            float pub=page_ub[p]; if(pub<thresh_zero)continue;
            if(pub<thresh_l2){const XPv4SuperPage *sp=&xp->pages[p];float s=page_l3[p]+ln256;
                if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,sp->v_mean_i8,sp->v_sc);l=l*al+1;m=s;}
                else{float w=expf(s-m);avx2_accum_i8(acc,sp->v_mean_i8,w*sp->v_sc);l+=w;} continue;}
            if(pub<thresh){for(int pc=0;pc<16;pc++){int g=p*16+pc;float s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&xp->k_l2_i8[g*64])*base_mult*xp->k_l2_sc[g]+ln16;
                if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&xp->v_l2_i8[g*64],xp->v_l2_sc[g]);l=l*al+1;m=s;}
                else{float w=expf(s-m);avx2_accum_i8(acc,&xp->v_l2_i8[g*64],w*xp->v_l2_sc[g]);l+=w;}} continue;}
            for(int pc=0;pc<16;pc++){int g=p*16+pc;float csc=xp->C_scale[g];
                float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,&xp->C_L_q[g*64],&xp->C_U_q[g*64])*base_mult*csc+q_err_slack*csc;
                float l2_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&xp->k_l2_i8[g*64])*base_mult*xp->k_l2_sc[g];
                float ub_ball=l2_s+q_err_slack*xp->k_l2_sc[g]+q_ball_mult*xp->C_radius[g];
                if((ub_box<ub_ball?ub_box:ub_ball)<thresh){float s=l2_s+ln16;
                    if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&xp->v_l2_i8[g*64],xp->v_l2_sc[g]);l=l*al+1;m=s;}
                    else{float w=expf(s-m);avx2_accum_i8(acc,&xp->v_l2_i8[g*64],w*xp->v_l2_sc[g]);l+=w;}
                } else { ck++; __m256 sv=_mm256_set1_ps(base_mult*csc); int bt=g*16; float vsc=xp->v_sc[g];
                    __m128i d0=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&xp->k_i8[(bt+0)*64]);
                    __m128i d1=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&xp->k_i8[(bt+4)*64]);
                    __m128i d2=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&xp->k_i8[(bt+8)*64]);
                    __m128i d3=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&xp->k_i8[(bt+12)*64]);
                    __m256 s0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d1,d0)),sv), s1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d3,d2)),sv);
                    float sb[16] __attribute__((aligned(32))); _mm256_store_ps(sb,s0); _mm256_store_ps(sb+8,s1);
                    float cm=-1e30f; int ca=bt; for(int i=0;i<16;i++)if(sb[i]>cm){cm=sb[i];ca=bt+i;} if(cm>l0m){l0m=cm;l0a=ca;}
                    float nm=(cm>m)?cm:m; __m256 vm=_mm256_set1_ps(nm);
                    __m256 w0=fast_exp256_ps(_mm256_sub_ps(s0,vm)), w1=fast_exp256_ps(_mm256_sub_ps(s1,vm));
                    float wb[16] __attribute__((aligned(32))); _mm256_store_ps(wb,w0); _mm256_store_ps(wb+8,w1);
                    if(cm>m&&l>0.0){float al=expf(m-nm);__m256 val=_mm256_set1_ps(al);for(int d=0;d<64;d+=8)_mm256_storeu_ps(acc+d,_mm256_mul_ps(_mm256_loadu_ps(acc+d),val));l*=al;}
                    m=nm; l+=(double)avx2_hsum_ps(_mm256_add_ps(w0,w1));
                    for(int i=0;i<16;i++) avx2_accum_i8(acc,&xp->v_i8[(bt+i)*64],wb[i]*vsc);
                }
            }
        }
        tm[tid]=m; tl[tid]=l; tl0m[tid]=l0m; tl0a[tid]=l0a; memcpy(&tacc[tid*64],acc,256);
    }
    int nt=omp_get_max_threads(); float gm=-1e30f, g0m=m_best; int g0a=arg_best;
    for(int i=0;i<nt;i++){if(tl[i]>0&&tm[i]>gm)gm=tm[i]; if(tl0m[i]>g0m){g0m=tl0m[i];g0a=tl0a[i];}}
    double gl=0; float gacc[64]={0}; for(int i=0;i<nt;i++){if(tl[i]==0)continue;float w=expf(tm[i]-gm);gl+=tl[i]*w;for(int d=0;d<64;d++)gacc[d]+=w*tacc[i*64+d];}
    float il=(float)(1.0/gl); for(int d=0;d<64;d++)out[d]=gacc[d]*il;
    *out_orig_arg = xp->orig_id[g0a]; *out_ck = ck; free(tacc);
}

static float cosine_sim(const float *a, const float *b){
    double dot=0,na=0,nb=0; for(int d=0;d<64;d++){dot+=(double)a[d]*b[d];na+=(double)a[d]*a[d];nb+=(double)b[d]*b[d];}
    return (float)(dot/(sqrt(na)*sqrt(nb)+1e-18));
}

int main(int argc, char **argv){
    int smoke = (argc > 1 && strcmp(argv[1], "smoke") == 0);
    int N = smoke ? 8192 : 1048576;
    float strength = getenv("STR") ? (float)atof(getenv("STR")) : 14.70f;

    float *K = aligned_alloc64((size_t)N*64*4), *V = aligned_alloc64((size_t)N*64*4);
    int *orig_id = aligned_alloc64((size_t)N*4);
    uint64_t rng = 5551212ULL;

    int n_concepts = smoke ? 64 : 1024;
    float *concepts_k = aligned_alloc64((size_t)n_concepts*64*4);
    float *concepts_v = aligned_alloc64((size_t)n_concepts*64*4);
    for(int c=0;c<n_concepts;c++) for(int d=0;d<64;d++){ concepts_k[c*64+d]=0.25f*rand_normal(&rng); concepts_v[c*64+d]=0.25f*rand_normal(&rng); }

    for(int t=0;t<N;t++){
        int c = (int)(splitmix64(&rng) % (uint64_t)n_concepts);
        for(int d=0;d<64;d++){ K[t*64+d]=concepts_k[c*64+d]+0.03f*rand_normal(&rng); V[t*64+d]=concepts_v[c*64+d]+0.03f*rand_normal(&rng); }
        orig_id[t] = t;
    }
    int target_orig = smoke ? 5123 : 742193;
    float Q[64], Vs[64]; float qn2=0;
    for(int d=0;d<64;d++){ Q[d]=rand_normal(&rng); qn2+=Q[d]*Q[d]; Vs[d]=rand_normal(&rng); }
    float sk = strength * 8.0f / qn2;
    for(int d=0;d<64;d++){ K[target_orig*64+d] = Q[d]*sk; V[target_orig*64+d] = Vs[d]; }

    for(int i=N-1;i>0;i--){
        int j = (int)(splitmix64(&rng) % (uint64_t)(i+1));
        if(i != j){
            float tmp[64];
            memcpy(tmp, &K[i*64], 256); memcpy(&K[i*64], &K[j*64], 256); memcpy(&K[j*64], tmp, 256);
            memcpy(tmp, &V[i*64], 256); memcpy(&V[i*64], &V[j*64], 256); memcpy(&V[j*64], tmp, 256);
            int oi = orig_id[i]; orig_id[i] = orig_id[j]; orig_id[j] = oi;
        }
    }

    printf("=== XENO-SORT ON 100%% SCRAMBLED VECTORS (N=%d, strength=%.2f) ===\n", N, strength);

    double mean_crad_unsorted = 0;
    XPv4Sorted xp_unsorted = build_xpv4_from(K, V, orig_id, N, &mean_crad_unsorted);
    float o_uns[64]; int arg_uns=0, ck_uns=0;
    double mn_uns=1e9;
    for(int r=0;r<(smoke?2:5);r++){ double t0=now_ms(); decode_xp(&xp_unsorted, Q, 5.0f, o_uns, &arg_uns, &ck_uns); double dt=now_ms()-t0; if(dt<mn_uns)mn_uns=dt; }
    printf("  [BEFORE XENO-SORT] mean_C_radius=%.3f | min=%.3fms | ck=%d/%d (%.1f%%) | arg=%d cos_Sec=%.5f\n",
           mean_crad_unsorted, mn_uns, ck_uns, xp_unsorted.M2, 100.0*ck_uns/xp_unsorted.M2, arg_uns, cosine_sim(o_uns, Vs));
    free_xp(&xp_unsorted);

    double sort_ms = xeno_hilbert_sort(N, K, V, orig_id);
    double mean_crad_sorted = 0;
    XPv4Sorted xp_sorted = build_xpv4_from(K, V, orig_id, N, &mean_crad_sorted);
    float o_srt[64]; int arg_srt=0, ck_srt=0;
    double mn_srt=1e9;
    for(int r=0;r<(smoke?2:15);r++){ double t0=now_ms(); decode_xp(&xp_sorted, Q, 5.0f, o_srt, &arg_srt, &ck_srt); double dt=now_ms()-t0; if(dt<mn_srt)mn_srt=dt; }
    printf("  [AFTER  XENO-SORT (%.1f ms)] mean_C_radius=%.3f | min=%.3fms (%.1fx) | ck=%d/%d (%.4f%%) | orig_arg=%d/%d cos_Sec=%.5f\n",
           sort_ms, mean_crad_sorted, mn_srt, mn_uns/mn_srt, ck_srt, xp_sorted.M2, 100.0*ck_srt/xp_sorted.M2, arg_srt, target_orig, cosine_sim(o_srt, Vs));
    free_xp(&xp_sorted);

    free(K); free(V); free(orig_id); free(concepts_k); free(concepts_v);
    return 0;
}
