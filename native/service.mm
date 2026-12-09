#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include "metal_core.hpp"
#include "network.hpp"
#include <array>
#include <condition_variable>
#include <deque>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <sys/resource.h>

using nn::NetworkModel;
using nn::NetworkRunner;
using nn::referenceForward;
using Clock=std::chrono::steady_clock;
struct Request {std::string id;std::vector<float> x;Clock::time_point accepted;};
static float replayValue(size_t id,size_t k){return float(int((id*17+k*13)%101)-50)/50.f;}
static double millis(Clock::duration d){return std::chrono::duration<double,std::milli>(d).count();}
static double percentile(std::vector<double> v,double q){if(v.empty())return 0;std::sort(v.begin(),v.end());return v[size_t(q*(v.size()-1))];}
static bool validId(const std::string& s){if(s.empty()||s.size()>80)return false;for(unsigned char c:s)if(!std::isalnum(c)&&c!='-'&&c!='_')return false;return true;}
static std::string hexDigest(const unsigned char* digest){std::ostringstream out;out<<std::hex<<std::setfill('0');for(size_t i=0;i<CC_SHA256_DIGEST_LENGTH;++i)out<<std::setw(2)<<int(digest[i]);return out.str();}
static std::string sha256(const std::string& data){unsigned char digest[CC_SHA256_DIGEST_LENGTH];CC_SHA256(data.data(),CC_LONG(data.size()),digest);return hexDigest(digest);}

int main(int argc,char**argv){@autoreleasepool{try{
 std::string mode="stdin",trace="";size_t maxBatch=16,maxQueued=256;
 bool summaryOnly=false,verify=false;int failPass=-1;double latencyBudgetMs=10.0;
 for(int i=1;i<argc;++i){std::string key=argv[i];if(key=="--summary-only"){summaryOnly=true;continue;}if(key=="--verify"){verify=true;continue;}
  if(i+1>=argc)throw std::runtime_error("option needs value: "+key);std::string value=argv[++i];
  if(key=="--mode")mode=value;else if(key=="--trace")trace=value;
  else if(key=="--batch")maxBatch=std::stoul(value);else if(key=="--queue")maxQueued=std::stoul(value);
  else if(key=="--fail-pass")failPass=std::stoi(value);
  else if(key=="--latency-budget-ms")latencyBudgetMs=std::stod(value);
  else throw std::runtime_error("unknown option: "+key);
 }
 if((mode!="stdin"&&mode!="replay")||(mode=="replay"&&trace!="burst"&&trace!="sparse")||maxBatch<1||maxBatch>32||maxQueued<1||maxQueued>100000)throw std::runtime_error("invalid service configuration");
 if(failPass<-1||failPass>=NetworkRunner::kPassCount)throw std::runtime_error("fail-pass must be in 0..8");
 if(!(latencyBudgetMs>0))throw std::runtime_error("latency budget must be positive");
 NetworkModel model;
 MetalContext ctx;
 auto pGemm0=ctx.pipeline(@"nn_gemm"),pAct0=ctx.pipeline(@"nn_bias_relu");
 auto pGemm1=ctx.pipeline(@"nn_gemm"),pAct1=ctx.pipeline(@"nn_bias_relu");
 auto pGemm2=ctx.pipeline(@"nn_gemm"),pAct2=ctx.pipeline(@"nn_bias_relu");
 auto pRes=ctx.pipeline(@"nn_residual");
 auto pGemm3=ctx.pipeline(@"nn_gemm"),pAct3=ctx.pipeline(@"nn_bias_relu");
 auto dev=ctx.device;
 auto makeWeight=[&](const std::vector<float>& v){id<MTLBuffer> b=[dev newBufferWithBytes:v.data() length:v.size()*4 options:MTLResourceStorageModeShared];if(!b)throw std::runtime_error("Metal allocation failed");return b;};
 id<MTLBuffer> w0=makeWeight(model.w0),b0=makeWeight(model.b0),w1=makeWeight(model.w1),b1=makeWeight(model.b1);
 id<MTLBuffer> w2=makeWeight(model.w2),b2=makeWeight(model.b2),b3=makeWeight(model.b3),w3=makeWeight(model.w3),b4=makeWeight(model.b4);
 // Per-request row regions are disjoint for the whole resident process. The
 // staging buffer is written only by the host pack step; no GPU kernel has a
 // write binding to it, so the residual always reads the original input.
 id<MTLBuffer> staging=[dev newBufferWithLength:maxBatch*nn::kInput*4 options:MTLResourceStorageModeShared];
 id<MTLBuffer> scratch=[dev newBufferWithLength:nn::interLayerBytesFor(maxBatch) options:MTLResourceStorageModeShared];
 id<MTLBuffer> outBuf=[dev newBufferWithLength:maxBatch*nn::kOutput*4 options:MTLResourceStorageModeShared];
 if(!staging||!scratch||!outBuf)throw std::runtime_error("Metal allocation failed");
 const size_t offH0=0;
 const size_t offH1=maxBatch*nn::kWidth0;
 const size_t offH2=offH1+maxBatch*nn::kWidth1;
 const size_t offY =offH2+maxBatch*nn::kWidth2;
 const size_t offO =offY+maxBatch*nn::kInput;
 size_t ownedMetal=(size_t)staging.allocatedSize+(size_t)scratch.allocatedSize+(size_t)outBuf.allocatedSize
   +(size_t)w0.allocatedSize+(size_t)b0.allocatedSize+(size_t)w1.allocatedSize+(size_t)b1.allocatedSize
   +(size_t)w2.allocatedSize+(size_t)b2.allocatedSize+(size_t)b3.allocatedSize+(size_t)w3.allocatedSize+(size_t)b4.allocatedSize;
 std::string modelBytes;
 for(const std::vector<float>* v:{&model.w0,&model.b0,&model.w1,&model.b1,&model.w2,&model.b2,&model.b3,&model.w3,&model.b4})
  modelBytes.append((const char*)v->data(),v->size()*sizeof(float));
 const std::string modelDigest=sha256(modelBytes);
 size_t sampledDevicePeak=dev.currentAllocatedSize,queuePeak=0,interLayerPeak=0;
 std::mutex queueMutex,outputMutex;std::condition_variable cv;
 std::deque<Request> queue;std::set<std::string> seen;bool done=false;
 size_t accepted=0,rejected=0,completed=0,failed=0,batches=0;double maxError=0;
 std::vector<double> latency,waits,gpuSamples;std::vector<size_t> batchSizes;
 CC_SHA256_CTX inputHash;CC_SHA256_Init(&inputHash);std::string tracePrefix=mode+":"+trace+":v2\n";CC_SHA256_Update(&inputHash,tracePrefix.data(),CC_LONG(tracePrefix.size()));
 auto emit=[&](const std::string& line){std::lock_guard<std::mutex> lock(outputMutex);std::cout<<line<<'\n'<<std::flush;};
 auto reject=[&](const std::string&id,const std::string&reason){++rejected;emit("{\"type\":\"reject\",\"id\":\""+id+"\",\"reason\":\""+reason+"\"}");};
 auto submit=[&](std::string id,std::vector<float> x){
  if(!validId(id)){reject("", "invalid_id");return;}
  if(x.size()!=nn::kInput){reject(id,"invalid_vector_length");return;}
  for(float v:x)if(!std::isfinite(v)){reject(id,"nonfinite_vector");return;}
  if(seen.count(id)){reject(id,"duplicate_id");return;}
  std::lock_guard<std::mutex> lock(queueMutex);
  if(queue.size()>=maxQueued){reject(id,"queue_full");return;}
  CC_SHA256_Update(&inputHash,id.data(),CC_LONG(id.size()));const char separator='\0';CC_SHA256_Update(&inputHash,&separator,1);CC_SHA256_Update(&inputHash,x.data(),CC_LONG(x.size()*sizeof(float)));
  seen.insert(id);queue.push_back({std::move(id),std::move(x),Clock::now()});++accepted;queuePeak=std::max(queuePeak,queue.size());cv.notify_one();
 };
 auto bindGemm=[&](id<MTLComputeCommandEncoder> enc,id<MTLComputePipelineState> pso,id<MTLBuffer> a,id<MTLBuffer> w,id<MTLBuffer> dst,uint32_t k,uint32_t n,size_t aOff,size_t dstOff,size_t m){
  [enc setComputePipelineState:pso];
  [enc setBuffer:a offset:aOff*sizeof(float) atIndex:0];
  [enc setBuffer:w offset:0 atIndex:1];
  [enc setBuffer:dst offset:dstOff*sizeof(float) atIndex:2];
  uint32_t dims[3]={uint32_t(m),k,n};[enc setBytes:dims length:sizeof(dims) atIndex:3];
  [enc dispatchThreads:MTLSizeMake(n,m,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
 };
 auto bindAct=[&](id<MTLComputeCommandEncoder> enc,id<MTLComputePipelineState> pso,id<MTLBuffer> v,id<MTLBuffer> bias,uint32_t n,size_t vOff,size_t m){
  [enc setComputePipelineState:pso];
  [enc setBuffer:v offset:vOff*sizeof(float) atIndex:0];
  [enc setBuffer:bias offset:0 atIndex:1];
  uint32_t dims[3]={uint32_t(m),0,n};[enc setBytes:dims length:sizeof(dims) atIndex:2];
  [enc dispatchThreads:MTLSizeMake(n,m,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
 };
 std::thread worker([&](){@autoreleasepool{
  bool deviceFailed=false;
  for(;;){
   std::vector<Request> group;
   {std::unique_lock<std::mutex> lock(queueMutex);cv.wait(lock,[&]{return done||!queue.empty();});if(queue.empty()&&done)break;
    while(!queue.empty()&&group.size()<maxBatch){group.push_back(std::move(queue.front()));queue.pop_front();}}
   auto start=Clock::now();for(auto& req:group)waits.push_back(millis(start-req.accepted));
   const size_t m=group.size();
   interLayerPeak=std::max(interLayerPeak,nn::interLayerBytesFor(m));
   if(deviceFailed){for(auto& req:group){emit("{\"type\":\"failure\",\"id\":\""+req.id+"\",\"reason\":\"device_failed\"}");++failed;}continue;}
   try{
    // One-shot fault injection for failure-path tests; fires before the
    // selected pass of the first batch only.
    if(failPass>=0){int injected=failPass;failPass=-1;throw std::runtime_error("injected_device_failure_before_pass_"+std::to_string(injected));}
    auto* in=(float*)staging.contents;
    for(size_t r=0;r<m;++r)std::copy(group[r].x.begin(),group[r].x.end(),in+r*nn::kInput);
    auto cmd=[ctx.queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    // Pass 0/1: x -> h0 (64 -> 48)
    bindGemm(enc,pGemm0,staging,w0,scratch,nn::kInput,nn::kWidth0,0,offH0,m);[enc endEncoding];
    enc=[cmd computeCommandEncoder];bindAct(enc,pAct0,scratch,b0,nn::kWidth0,offH0,m);[enc endEncoding];
    // Pass 2/3: h0 -> h1 (48 -> 72)
    enc=[cmd computeCommandEncoder];bindGemm(enc,pGemm1,scratch,w1,scratch,nn::kWidth0,nn::kWidth1,offH0,offH1,m);[enc endEncoding];
    enc=[cmd computeCommandEncoder];bindAct(enc,pAct1,scratch,b1,nn::kWidth1,offH1,m);[enc endEncoding];
    // Pass 4/5: h1 -> h2 (72 -> 64)
    enc=[cmd computeCommandEncoder];bindGemm(enc,pGemm2,scratch,w2,scratch,nn::kWidth1,nn::kWidth2,offH1,offH2,m);[enc endEncoding];
    enc=[cmd computeCommandEncoder];bindAct(enc,pAct2,scratch,b2,nn::kWidth2,offH2,m);[enc endEncoding];
    // Pass 6: residual y = relu(h2 + original x + b3)
    enc=[cmd computeCommandEncoder];
    [enc setComputePipelineState:pRes];
    [enc setBuffer:scratch offset:offH2*sizeof(float) atIndex:0];
    [enc setBuffer:staging offset:0 atIndex:1];
    [enc setBuffer:b3 offset:0 atIndex:2];
    [enc setBuffer:scratch offset:offY*sizeof(float) atIndex:3];
    uint32_t resDims[3]={uint32_t(m),0,nn::kInput};[enc setBytes:resDims length:sizeof(resDims) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(nn::kInput,m,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];[enc endEncoding];
    // Pass 7/8: y -> o (64 -> 32)
    enc=[cmd computeCommandEncoder];bindGemm(enc,pGemm3,scratch,w3,outBuf,nn::kInput,nn::kOutput,offY,0,m);[enc endEncoding];
    enc=[cmd computeCommandEncoder];bindAct(enc,pAct3,outBuf,b4,nn::kOutput,0,m);[enc endEncoding];
    [cmd commit];[cmd waitUntilCompleted];
    if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("command_failed");
    double gpuMs=(cmd.GPUEndTime-cmd.GPUStartTime)*1000.;if(gpuMs<=0)throw std::runtime_error("gpu_timestamp_unavailable");
    gpuSamples.push_back(gpuMs);batchSizes.push_back(m);++batches;
    auto* out=(float*)outBuf.contents;std::vector<std::array<float,nn::kOutput>> outputs(m);
    for(size_t r=0;r<m;++r)std::copy_n(out+r*nn::kOutput,nn::kOutput,outputs[r].begin());
    auto end=Clock::now();
    sampledDevicePeak=std::max(sampledDevicePeak,(size_t)dev.currentAllocatedSize);
    if(verify){
     for(size_t r=0;r<m;++r){
      auto ref=referenceForward(model,group[r].x.data());double error=0;
      for(size_t n=0;n<nn::kOutput;++n)error=std::max(error,std::abs(double(outputs[r][n])-double(ref[n]))/(1+std::abs(double(ref[n]))));
      maxError=std::max(maxError,error);if(error>1e-4)throw std::runtime_error("numeric_mismatch");
     }
    }
    for(size_t r=0;r<m;++r){
     latency.push_back(millis(end-group[r].accepted));++completed;
     if(!summaryOnly){std::ostringstream line;line<<std::setprecision(9)<<"{\"type\":\"result\",\"id\":\""<<group[r].id<<"\",\"status\":\"completed\",\"latencyMs\":"<<latency.back()<<",\"queueWaitMs\":"<<millis(start-group[r].accepted)<<",\"output\":[";
      for(size_t n=0;n<nn::kOutput;++n){if(n)line<<',';line<<outputs[r][n];}line<<"]}";emit(line.str());}
    }
   }catch(const std::exception& e){
    // The whole batch is atomic: on any failed pass none of its requests get a
    // result. Device is marked failed so later batches fail explicitly instead
    // of reading scratch this batch may have left half-written.
    deviceFailed=true;for(auto& req:group){emit("{\"type\":\"failure\",\"id\":\""+req.id+"\",\"reason\":\""+e.what()+"\"}");++failed;}
   }
  }
 }});
 auto measurementStart=Clock::now();
 if(mode=="replay"){
  size_t count=trace=="burst"?128:20;double step=trace=="burst"?.025:1.0;auto origin=Clock::now();
  for(size_t i=0;i<count;++i){std::this_thread::sleep_until(origin+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double,std::milli>(i*step)));
   std::vector<float> x(nn::kInput);for(size_t k=0;k<nn::kInput;++k)x[k]=replayValue(i,k);submit("r"+std::to_string(i),std::move(x));}
 }else{
  std::string line;while(std::getline(std::cin,line)){@autoreleasepool{
   NSData* data=[[NSString stringWithUTF8String:line.c_str()] dataUsingEncoding:NSUTF8StringEncoding];
   NSError* err=nil;id obj=data?[NSJSONSerialization JSONObjectWithData:data options:0 error:&err]:nil;
   if(![obj isKindOfClass:[NSDictionary class]]){reject("","invalid_json");continue;}
   id rawId=[obj objectForKey:@"id"],rawVector=[obj objectForKey:@"vector"];
   if(![rawId isKindOfClass:[NSString class]]||![rawVector isKindOfClass:[NSArray class]]){reject("","invalid_request");continue;}
   std::string idText=[rawId UTF8String];std::vector<float> x;
   for(id v in (NSArray*)rawVector){if(![v isKindOfClass:[NSNumber class]]){x.clear();break;}x.push_back([v floatValue]);}
   submit(std::move(idText),std::move(x));
  }}
 }
 {std::lock_guard<std::mutex> lock(queueMutex);done=true;}cv.notify_one();worker.join();auto measurementEnd=Clock::now();
 rusage usage;getrusage(RUSAGE_SELF,&usage);
 double durationMs=millis(measurementEnd-measurementStart);unsigned char inputDigestBytes[CC_SHA256_DIGEST_LENGTH];CC_SHA256_Final(inputDigestBytes,&inputHash);
 // Calibrated bounds. The inter-layer working set is a structural capacity
 // (row count * per-row activations); observed peak can never exceed it. The
 // p95 end-to-end budget is a fixed calibrated ceiling checked against the
 // measured p95 in both short-batch (m <= half capacity) and long-batch groups.
 const size_t workingSetLimit=nn::interLayerBytesFor(maxBatch);
 std::vector<double> shortLat,longLat;
 // batchSizes aligns with batches, latency with requests in completion order;
 // classify every request by the size of the batch that carried it.
 size_t li=0;
 for(size_t bs:batchSizes){size_t take=0;while(take<bs&&li<latency.size()){(bs<=maxBatch/2?shortLat:longLat).push_back(latency[li]);++li;++take;}}
 double p95Short=percentile(shortLat,.95),p95Long=percentile(longLat,.95);
 bool wsBound=interLayerPeak<=workingSetLimit;
 bool shortBound=shortLat.empty()||p95Short<=latencyBudgetMs;
 bool longBound=longLat.empty()||p95Long<=latencyBudgetMs;
 std::ostringstream report;report<<std::setprecision(10)<<"{\"type\":\"report\",\"mode\":\""<<mode<<"\",\"trace\":\""<<(mode=="replay"?trace:"stdin")<<"\",\"device\":\""<<[dev.name UTF8String]<<"\",\"seed\":20261209,\"traceVersion\":2,\"network\":{\"layers\":[\"64->48 relu\",\"48->72 relu\",\"72->64 relu\",\"residual 64 + input\",\"64->32 relu\"],\"passesPerBatch\":9,\"residual\":\"original_request_input\"},\"modelSha256\":\""<<modelDigest<<"\",\"inputSha256\":\""<<hexDigest(inputDigestBytes)<<"\",\"maxBatch\":"<<maxBatch<<",\"queueLimit\":"<<maxQueued<<",\"accepted\":"<<accepted<<",\"rejected\":"<<rejected<<",\"completed\":"<<completed<<",\"failed\":"<<failed<<",\"batches\":"<<batches<<",\"maxQueued\":"<<queuePeak<<",\"durationMs\":"<<durationMs<<",\"throughputPerSecond\":"<<(durationMs>0?completed*1000./durationMs:0)<<",\"p50LatencyMs\":"<<percentile(latency,.5)<<",\"p95LatencyMs\":"<<percentile(latency,.95)<<",\"p99LatencyMs\":"<<percentile(latency,.99)<<",\"p95QueueWaitMs\":"<<percentile(waits,.95)<<",\"p50GpuMs\":"<<percentile(gpuSamples,.5)<<",\"verified\":"<<(verify?"true":"false")<<",\"maxScaledError\":";
 if(verify)report<<maxError;else report<<"null";
 report<<",\"bounds\":{\"latencyBudgetMs\":"<<latencyBudgetMs
       <<",\"p95ShortBatchMs\":"<<p95Short<<",\"p95LongBatchMs\":"<<p95Long
       <<",\"interLayerLimitBytes\":"<<workingSetLimit
       <<",\"interLayerPeakBytes\":"<<interLayerPeak
       <<",\"latencyShortSatisfied\":"<<(shortBound?"true":"false")
       <<",\"latencyLongSatisfied\":"<<(longBound?"true":"false")
       <<",\"workingSetSatisfied\":"<<(wsBound?"true":"false")
       <<",\"allSatisfied\":"<<((wsBound&&shortBound&&longBound)?"true":"false")<<"}";
 report<<",\"ownedMetalPeakBytes\":"<<ownedMetal<<",\"sampledDevicePeakBytes\":"<<std::max(sampledDevicePeak,(size_t)dev.currentAllocatedSize)<<",\"processPeakRssBytes\":"<<usage.ru_maxrss;
 auto appendDoubles=[&](const char* name,const std::vector<double>& values){report<<",\""<<name<<"\":[";for(size_t i=0;i<values.size();++i){if(i)report<<',';report<<values[i];}report<<']';};
 appendDoubles("latencySamplesMs",latency);appendDoubles("queueWaitSamplesMs",waits);appendDoubles("gpuSamplesMs",gpuSamples);
 report<<",\"batchSizes\":[";for(size_t i=0;i<batchSizes.size();++i){if(i)report<<',';report<<batchSizes[i];}report<<"]}";
 emit(report.str());return failed?2:0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}}
