// SPDX-License-Identifier: Apache-2.0
// Deterministic lowering from the five registered L2P1 recipes.
using U=unsigned;
struct In116{U a,b,c,n; unsigned char data[64];};
static_assert(sizeof(In116)==80 && sizeof(U)==4,"layout");
#ifdef __CUDACC__
#define OP __host__ __device__ __forceinline__
#else
#define OP inline
#endif
OP U stepJson(U s,U x){
 if(s==0&&x==123)return 1;
 if((s==1||s==3)&&x==34)return s+1;
 if(s==2&&x==110)return 3;
 if(s==4&&x==58)return 5;
 if(s==5&&x==48)return 6;
 if(s==5&&x>=49&&x<=57)return 7;
 if((s==7||s==8)&&x>=48&&x<=57)return s+1;
 if(s>=6&&s<=9&&x==125)return 10;
 return 11;
}
OP U stepBracket(U s,U x){
 return (s<8&&x==40)?s+1:((s>0&&s<=8&&x==41)?s-1:9);
}
OP U stepCheck(U s,U x){return ((s<<8)+s+x)%65521u;}
// L2P1mis! | primitive json v1
OP U jsonEval(const In116& v){
 if(v.n>64u)return 0xffffffffu;
 U s=0;
#ifdef __CUDACC__
 #pragma unroll 1
#endif
 for(U j=0;j<v.n;j++)s=stepJson(s,v.data[j]);
 return s==10;
}
#ifdef __CUDACC__
extern "C" __global__ void json116(const In116* __restrict__ in,U* __restrict__ results,U n){
 const U i=blockIdx.x*blockDim.x+threadIdx.x;
 if(n<=32u && i<n)results[i]=jsonEval(in[i]);
}
#endif
// L2P1mis! | primitive bracket v1
OP U bracketEval(const In116& v){
 if(v.n>64u)return 0xffffffffu;
 U s=0;
#ifdef __CUDACC__
 #pragma unroll 1
#endif
 for(U j=0;j<v.n;j++)s=stepBracket(s,v.data[j]);
 return s==0;
}
#ifdef __CUDACC__
extern "C" __global__ void bracket116(const In116* __restrict__ in,U* __restrict__ results,U n){
 const U i=blockIdx.x*blockDim.x+threadIdx.x;
 if(n<=32u && i<n)results[i]=bracketEval(in[i]);
}
#endif
// L2P1nfa! | primitive schema v1
OP U schemaEval(const In116& v){
 return (v.a>=2u && v.a<=2048u && (v.a&1u)==0);
}
#ifdef __CUDACC__
extern "C" __global__ void schema116(const In116* __restrict__ in,U* __restrict__ results,U n){
 const U i=blockIdx.x*blockDim.x+threadIdx.x;
 if(n<=32u && i<n)results[i]=schemaEval(in[i]);
}
#endif
// L2P1mlumlumlu! | primitive arithmetic v1
OP U arithmeticEval(const In116& v){
 return (v.a<65536u && v.b<65536u && v.c<65536u)?v.a*v.b+v.c:0xffffffffu;
}
#ifdef __CUDACC__
extern "C" __global__ void arithmetic116(const In116* __restrict__ in,U* __restrict__ results,U n){
 const U i=blockIdx.x*blockDim.x+threadIdx.x;
 if(n<=32u && i<n)results[i]=arithmeticEval(in[i]);
}
#endif
// L2P1mis! | primitive checksum v1
OP U checksumEval(const In116& v){
 if(v.n>64u)return 0xffffffffu;
 U s=0;
#ifdef __CUDACC__
 #pragma unroll 1
#endif
 for(U j=0;j<v.n;j++)s=stepCheck(s,v.data[j]);
 return s;
}
#ifdef __CUDACC__
extern "C" __global__ void checksum116(const In116* __restrict__ in,U* __restrict__ results,U n){
 const U i=blockIdx.x*blockDim.x+threadIdx.x;
 if(n<=32u && i<n)results[i]=checksumEval(in[i]);
}
#endif
