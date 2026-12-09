#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdexcept>

// Multi-layer inference kernels for the resident service. The network is
//
//   h0 = relu(x W0 + b0)  (64 -> 48)
//   h1 = relu(h0 W1 + b1) (48 -> 72)
//   h2 = relu(h1 W2 + b2) (72 -> 64)
//   y  = relu(h2 + x + b3) residual against the request's ORIGINAL input
//   o  = relu(y W3 + b4)  (64 -> 32)
//
// Every pass fully overwrites its destination (GEMM passes zero the
// accumulator first; activation/residual passes write every element). All
// activations live in one flat per-batch scratch buffer at fixed offsets, and
// request r always owns row r: concurrent batches cannot read another
// request's previous-layer output because there is exactly one batch in
// flight and rows are disjoint. The input staging region is never written by
// any kernel, so the residual is guaranteed to see the original request input.
static NSString* nnSource = @R"METAL(
#include <metal_stdlib>
using namespace metal;

struct LayerShape { uint m, k, n; };
struct ScratchOffsets { uint h0, h1, h2, y, o; };

kernel void nn_gemm(device const float* a [[buffer(0)]],
                    device const float* w [[buffer(1)]],
                    device float* dst [[buffer(2)]],
                    constant LayerShape& s [[buffer(3)]],
                    uint2 p [[thread_position_in_grid]]) {
  if (p.y >= s.m || p.x >= s.n) return;
  float acc = 0.f;
  for (uint k = 0; k < s.k; ++k) acc += a[p.y * s.k + k] * w[k * s.n + p.x];
  dst[p.y * s.n + p.x] = acc;
}

kernel void nn_bias_relu(device float* v [[buffer(0)]],
                         device const float* bias [[buffer(1)]],
                         constant LayerShape& s [[buffer(2)]],
                         uint2 p [[thread_position_in_grid]]) {
  if (p.y >= s.m || p.x >= s.n) return;
  uint idx = p.y * s.n + p.x;
  v[idx] = max(0.f, v[idx] + bias[p.x]);
}

// Residual: y[r,c] = relu(h2[r,c] + x[r,c] + b3[c]). x is read-only staging.
kernel void nn_residual(device const float* h2 [[buffer(0)]],
                        device const float* x [[buffer(1)]],
                        device const float* bias [[buffer(2)]],
                        device float* y [[buffer(3)]],
                        constant LayerShape& s [[buffer(4)]],
                        uint2 p [[thread_position_in_grid]]) {
  if (p.y >= s.m || p.x >= s.n) return;
  uint idx = p.y * s.n + p.x;
  y[idx] = max(0.f, h2[idx] + x[idx] + bias[p.x]);
}
)METAL";

// Legacy single-pass GEMM kernels retained unchanged for native/bench.mm.
static NSString* source = @R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Shape {uint m,k,n;};
kernel void gemm(device const float*a[[buffer(0)]],device const float*b[[buffer(1)]],device const float*bias[[buffer(2)]],device float*out[[buffer(3)]],constant Shape&s[[buffer(4)]],uint2 p[[thread_position_in_grid]]){
 if(p.y>=s.m||p.x>=s.n)return;float acc=0;for(uint k=0;k<s.k;k++)acc+=a[p.y*s.k+k]*b[k*s.n+p.x];out[p.y*s.n+p.x]=acc;
}
kernel void fused(device const float*a[[buffer(0)]],device const float*b[[buffer(1)]],device const float*bias[[buffer(2)]],device float*out[[buffer(3)]],constant Shape&s[[buffer(4)]],uint2 p[[thread_position_in_grid]]){
 if(p.y>=s.m||p.x>=s.n)return;float acc=0;for(uint k=0;k<s.k;k++)acc+=a[p.y*s.k+k]*b[k*s.n+p.x];out[p.y*s.n+p.x]=max(0.f,acc+bias[p.x]);
}
kernel void bias_add(device const float*in[[buffer(0)]],device const float*bias[[buffer(1)]],device float*out[[buffer(2)]],constant Shape&s[[buffer(3)]],uint p[[thread_position_in_grid]]){if(p<s.m*s.n)out[p]=in[p]+bias[p%s.n];}
kernel void relu(device const float*in[[buffer(0)]],device float*out[[buffer(1)]],constant Shape&s[[buffer(2)]],uint p[[thread_position_in_grid]]){if(p<s.m*s.n)out[p]=max(0.f,in[p]);}
)METAL";

struct MetalContext {
 id<MTLDevice>device;id<MTLCommandQueue>queue;id<MTLLibrary>lib;
 MetalContext(){device=MTLCreateSystemDefaultDevice();if(!device)throw std::runtime_error("GPU blocked: no Metal device");queue=[device newCommandQueue];NSError*err=nil;MTLCompileOptions*opts=[MTLCompileOptions new];opts.fastMathEnabled=NO;
  NSString*joined=[NSString stringWithFormat:@"%@\n%@",nnSource,source];
  lib=[device newLibraryWithSource:joined options:opts error:&err];if(!lib)throw std::runtime_error([[err description]UTF8String]);}
 id<MTLComputePipelineState> pipeline(NSString*name){NSError*err=nil;auto p=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];if(!p)throw std::runtime_error([[err description]UTF8String]);return p;}
};
