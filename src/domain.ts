export type Stats = { samplesMs: number[]; medianMs: number; bufferBytes: number; passes: number; maxAbsError: number; maxScaledError: number }
export type Row = { m: number; k: number; n: number; valid: boolean; checksum: number; unfused: Stats; fused: Stats }
export type Report = { backend: 'cpu' | 'metal'; status: 'measured' | 'blocked'; reason?: string; device?: string; compiler?: string; os?: string; seed?: number; warmups?: number; repeats?: number; timingScope?: string; memoryScope?: string; processPeakRssBytes?: number; results?: Row[] }
export type Benchmark = { generatedAt?: string; reports: Report[] }
export function measuredReports(data: Benchmark): Report[] { return data.reports.filter(r => r.status === 'measured' && r.results?.length) }
export function speedup(row: Row): number { return row.unfused.medianMs / row.fused.medianMs }

// Multi-layer resident inference service (native/service.mm) report contract.
// The network is 64 -> 48 -> 72 -> 64 -> (+residual input) -> 32, executed as
// nine ordered compute passes inside one command buffer per batch.
export type NetworkLayers = ['64->48 relu', '48->72 relu', '72->64 relu', 'residual 64 + input', '64->32 relu']
export type NetworkInfo = { layers: NetworkLayers; passesPerBatch: 9; residual: 'original_request_input' }
export type ServiceBounds = {
  latencyBudgetMs: number
  p95ShortBatchMs: number
  p95LongBatchMs: number
  interLayerLimitBytes: number
  interLayerPeakBytes: number
  latencyShortSatisfied: boolean
  latencyLongSatisfied: boolean
  workingSetSatisfied: boolean
  allSatisfied: boolean
}
export type ServiceReport = {
  type: 'report'
  mode: 'stdin' | 'replay' | 'ref'
  trace?: string
  seed: number
  traceVersion: number
  network: NetworkInfo
  modelSha256: string
  inputSha256: string
  maxBatch: number
  queueLimit: number
  accepted: number
  rejected: number
  completed: number
  failed: number
  batches: number
  maxQueued: number
  durationMs: number
  throughputPerSecond: number
  p50LatencyMs: number
  p95LatencyMs: number
  p99LatencyMs: number
  p95QueueWaitMs: number
  p50GpuMs: number
  verified: boolean
  maxScaledError: number | null
  bounds: ServiceBounds
  ownedMetalPeakBytes?: number
  sampledDevicePeakBytes?: number
  processPeakRssBytes?: number
  latencySamplesMs: number[]
  queueWaitSamplesMs: number[]
  gpuSamplesMs: number[]
  batchSizes: number[]
}
export function serviceCountsBalance(r: Pick<ServiceReport, 'accepted' | 'completed' | 'failed' | 'rejected' | 'batchSizes'>): boolean {
  // Every accepted request ends either completed or failed (never silently
  // dropped), and the batch row counts account for every completed request.
  const carried = r.batchSizes.reduce((a, b) => a + b, 0)
  return r.accepted === r.completed + r.failed && carried === r.completed
}
export function boundsHold(r: ServiceBounds): boolean {
  return r.workingSetSatisfied && r.latencyShortSatisfied &&
    r.latencyLongSatisfied && r.allSatisfied &&
    r.interLayerPeakBytes <= r.interLayerLimitBytes
}
