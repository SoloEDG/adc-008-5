import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { measuredReports, speedup, serviceCountsBalance, boundsHold, type Benchmark, type ServiceReport } from './domain'
test('committed report contains independent measured paths and no invented registers', () => {
 const data: Benchmark = JSON.parse(readFileSync('public/benchmark.json','utf8'))
 const reports = measuredReports(data)
 assert.ok(reports.some(r => r.backend === 'cpu'))
 for(const r of reports) for(const row of r.results!){
  assert.equal(row.valid,true); assert.equal(row.unfused.passes,3);assert.equal(row.fused.passes,1)
  assert.equal(row.unfused.samplesMs.length,r.repeats);assert.ok(speedup(row)>0)
  assert.equal(row.unfused.bufferBytes-row.fused.bufferBytes,row.m*row.n*8)
 }
 assert.ok(!JSON.stringify(data).includes('registers'))
})

const sampleService: ServiceReport = {
 type: 'report', mode: 'replay', trace: 'burst', seed: 20261209, traceVersion: 2,
 network: { layers: ['64->48 relu','48->72 relu','72->64 relu','residual 64 + input','64->32 relu'], passesPerBatch: 9, residual: 'original_request_input' },
 modelSha256: 'a'.repeat(64), inputSha256: 'b'.repeat(64),
 maxBatch: 16, queueLimit: 256, accepted: 128, rejected: 0, completed: 128, failed: 0,
 batches: 8, maxQueued: 16, durationMs: 12.5, throughputPerSecond: 10240,
 p50LatencyMs: 0.4, p95LatencyMs: 0.9, p99LatencyMs: 1.1, p95QueueWaitMs: 0.2, p50GpuMs: 0.3,
 verified: true, maxScaledError: 0.00001,
 bounds: { latencyBudgetMs: 10, p95ShortBatchMs: 0, p95LongBatchMs: 0.9,
  interLayerLimitBytes: 16 * 280 * 4, interLayerPeakBytes: 16 * 280 * 4,
  latencyShortSatisfied: true, latencyLongSatisfied: true, workingSetSatisfied: true, allSatisfied: true },
 latencySamplesMs: [], queueWaitSamplesMs: [], gpuSamplesMs: [], batchSizes: [16,16,16,16,16,16,16,16],
}

test('service report keeps residual on original input and nine passes', () => {
 assert.equal(sampleService.network.passesPerBatch, 9)
 assert.equal(sampleService.network.residual, 'original_request_input')
 assert.deepEqual(sampleService.network.layers[3], 'residual 64 + input')
})

test('accepted requests are fully accounted and bounds are internally consistent', () => {
 assert.ok(serviceCountsBalance(sampleService))
 assert.ok(boundsHold(sampleService.bounds))
 // A tail batch (last group smaller than a full batch) still balances.
 const tail: ServiceReport = { ...sampleService, accepted: 20, completed: 20, batches: 2, batchSizes: [16, 4] }
 assert.ok(serviceCountsBalance(tail))
 // A failed batch must surface as failures, never as silently lost requests.
 const failed: ServiceReport = { ...sampleService, accepted: 6, completed: 0, failed: 6, batches: 0, batchSizes: [] }
 assert.ok(serviceCountsBalance(failed))
})

test('bounds helper rejects exceeded latency or working-set limits', () => {
 const badLatency = { ...sampleService.bounds, latencyLongSatisfied: false, allSatisfied: false }
 assert.equal(boundsHold(badLatency), false)
 const badMemory = { ...sampleService.bounds, interLayerPeakBytes: sampleService.bounds.interLayerLimitBytes + 4 }
 assert.equal(boundsHold(badMemory), false)
})
