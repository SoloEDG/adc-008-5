# ADC-008 · Native GEMM Fusion Lab

真实 C++/Metal FP32 `A[M,K] × B[K,N] + bias[N] → ReLU` 基线，以及常驻的**多层残差网络推理服务**。未融合路径保存 GEMM、Bias、ReLU 三个输出，融合路径在 GEMM epilogue 写最终结果；两者均对独立 double 累加参考做校验。保留 GPU 题材，无浏览器模拟 GPU 数值。

## 运行

本次验证环境：macOS 26 / Darwin 25.5、Apple M4、Apple clang 21、Node/Vite。安装 Xcode Command Line Tools，`npm ci` 后：

```sh
npm run test:all
npm run bench:native
npm run dev -- --host 127.0.0.1
./native/bench --backend cpu --shape 127,65,131 --repeats 11
./native/network_sim selftest
printf '%s\n' '{"id":"r0","vector":[64 个数值]}' | ./native/network_sim ref
./native/network_sim inject 4 11
./native/network_layout
# 以下 Metal 命令需要 macOS：
./native/bench --backend metal --shape 127,65,131 --repeats 11
./native/service --mode replay --trace burst --batch 16 --summary-only --verify
./native/service --mode replay --trace sparse --batch 16 --summary-only
./native/service --mode stdin --batch 16 --fail-pass 4   # 失败路径演示
```

`--shape M,K,N` 为正整数，各维度最大 2048；默认三个形状含 127×65×131 尾部。`--repeats` 允许 2–1000。未知选项/非法形状返回非零。输入为固定 seed=20261209 的 xorshift32、有正负数。每条路径预热 3 次，逐次样本校验、输出所有耗时样本、中位数（偶数样本取中间两项平均）、误差和 checksum。误差检查采用 `abs(actual-reference) <= 1e-4*(1+abs(reference))`，仅为 FP32 基线的测试容差，不宣称覆盖极端消减或任意规模的数值保证。

`npm run bench:native` 生成 `public/benchmark.json`；网页只读取这份可复现测量快照，CPU 与 Metal 分开展示。GPU 数值校验失败立即失败；GPU 初始化/编译/执行失败时记录 `blocked` 和原因，绝不回退为 CPU 并标为 GPU。直接 Metal CLI 同时以非零退出。原根目录题面尚未重写，不代表本次基线能力或验收通过。

## 指标边界

CPU 为 steady_clock 真实批量内核墙钟时间：每组调用次数倍增到累计至少 0.1ms，除以实际调用数得到单次耗时，JSON 的 batchIterations 记录每组次数，避免极小矩阵落到时钟分辨率以下而导出零耗时；Metal 为完成 command buffer 的真实 GPUStartTime/GPUEndTime，包含其中的三个或一个 dispatch。分配、管线编译、host 上传和结果读取不在内核计时内。每个样本都等待完成后比对参考。基线先测未融合后测融合，未做交错随机化或统计置信推断，不把单批中位数差异当作普适加速结论。

`bufferBytes` 是每次执行所需输入和输出/中间张量的逻辑容量计算，不是实测 GPU 内存峰值；独立参考和 host 读回数组不计入它。`processPeakRssBytes` 是 getrusage 获取的整个进程 RSS 高水位，包括参考、host staging 和运行时，不能解释为单个 kernel 或显存峰值。寄存器数未测量，页面不提供代理值。GPU 时间不包含端到端调度/拷贝延迟。

当前 Metal 实现是一线程一输出的直接 GEMM，CPU 为行连续累加；服务可把同模型向量请求组成一次提交，但没有 autotune、tensor core、低精度量化、稀疏、异形矩阵批处理、stride、反向梯度或异步流水线。CPU 算法头文件是标准 C++，当前 CLI 依赖 macOS Foundation/Metal，其他系统需另接构建入口，不宣称跨平台验证完成。

## 最小请求服务

`native/service` 是常驻的真实 Metal 推理进程。启动时固定加载 seed=20261209 的整套 FP32 权重与偏置（9 个张量，布局见下节），接收长度 64 的向量，经完整多层网络后返回长度 32 的 ReLU 输出。`--mode stdin` 从 JSONL 逐行接收 `{"id":"req-1","vector":[64 个有限数值]}`；同次运行 id 不得重复。接纳时记录单调时钟、复制输入并放入有界队列，设备空闲就从队列取至多 `--batch` 个请求，把整批 9 个 pass 提交进一个真实 Metal command buffer，完成后按 id 回填。默认批上限 16（允许 1–32）、等待队列上限 256（`--queue` 可调）；不主动等满批。非法输入、重复 id 与队列满会返回带原因的 `reject`，GPU/校验失败返回 `failure`，EOF 时排空已接纳请求。`--summary-only` 仅省略成功请求的逐项输出，数值参考校验由 `--verify` 单独控制，`--fail-pass 0..8` 与 `--latency-budget-ms` 仅用于失败路径与界限测试。

回放模式 `--mode replay --trace burst|sparse` 走同一队列与 Metal 路径：burst 为 128 个请求、计划间隔 0.025 ms；sparse 为 20 个请求、计划间隔 1 ms（含一个 4 行末批）。向量由固定规则生成；报告附 `traceVersion=2`、网络结构、模型和已接纳输入的 SHA-256。`--verify` 逐项与独立 double 累加参考核对，报告最大缩放误差；稳态性能测量不启用时 `verified=false` 且误差为 `null`，避免把参考计算放进服务关键路径。报告包含接纳/完成/拒绝/失败数、批次数与批大小、队列高水位、吞吐、p50/p95/p99 端到端延迟及原始样本、队列等待、GPU 时间，以及下节的 `bounds` 标定块。端到端延迟从实际接纳到 GPU 完成，含打包、提交、等待与读回，不含启动时模型/管线编译。进程报告的 `ownedMetalPeakBytes` 是服务自有 Metal 资源的 `allocatedSize` 合计，`sampledDevicePeakBytes` 是 `MTLDevice.currentAllocatedSize` 在创建和批完成处的采样高水位，`processPeakRssBytes` 是整个进程 RSS 高水位；三者均不等于物理显存驻留峰值。回放到达时间是实验负载，不是产品 SLO。

## 多层残差推理服务（完整网络一次返回）

`native/service` 不再只做一层 GEMM。它在一个 Metal command buffer 内按顺序提交 **9 个 compute pass**，对同一批请求跑完整个网络并只返回最终 32 维结果，中间激活不出服务边界：

```
h0 = relu(x W0 + b0)      64 -> 48
h1 = relu(h0 W1 + b1)     48 -> 72     （隐藏层宽度变化）
h2 = relu(h1 W2 + b2)     72 -> 64
y  = relu(h2 + x + b3)    残差，x 是该请求的原输入
o  = relu(y W3 + b4)      64 -> 32     最终输出
```

每个 GEMM 是独立 pass（累加器先清零再写满目标区），bias+ReLU 与残差各为独立 pass；同一 command buffer 内 pass 间有 Metal 保证的依赖顺序。48/72 不是线程组宽度（8）的整数倍，`dispatchThreads` 依赖内核内边界判断处理尾部，宽度尾部被显式覆盖。

**隔离与残差正确性。** 设备同一时刻只有一个批在执行（worker 单线程 `waitUntilCompleted` 后才取下一批），不存在并发批共享层间缓冲。所有激活放在一块按批容量分配的扁平 scratch 中，请求 `r` 永远只读写自己的第 `r` 行（`offH0/offH1/offH2/offY` 为固定偏移），区域互不重叠，因此任何请求都不会串读另一请求的上一层输出。输入 staging 只由宿主机打包步骤写入，没有任何 GPU 内核持有它的写绑定；残差 pass 只读这块 staging，保证残差对应的是**同一请求的原输入**，重试或后续请求复用缓冲也不会覆盖它。

**末批与重试。** 批大小 1–32，最后一批可以不足整批；每个 pass 按实际行数 `m` 派发，scratch 按容量分配、按 `m` 计工作集。同一请求在同次运行内 id 唯一（重复 id 走 `reject`），调用方重新提交同一向量时，输出按位一致——`scripts/test-network.py` 用噪声请求穿插后的重试核对，`test-service.py` 在 Metal 上用独立 double 参考逐元素核对。

**失败不返回半成品。** 任一 pass 失败（`--fail-pass 0..8` 可在指定 pass 前注入一次性故障）整批原子失败：该批所有请求只收到 `failure`，绝不产出部分 `result`；设备标记 failed，后续批显式失败而不是读取可能被写了一半的 scratch。进程退出码在有失败时为 2。

**标定界限（报告 `bounds` 字段）。** 层间工作集是结构性容量 `批容量 × 每行激活（48+72+64+64+32=280 个 float）×4 字节`，观测峰值 `interLayerPeakBytes` 按实际批行数统计且不可能超过 `interLayerLimitBytes`。端到端 p95 延迟按短批（批大小 ≤ 容量一半）与长批分别统计（`p95ShortBatchMs`/`p95LongBatchMs`），对照 `--latency-budget-ms`（默认 10 ms，必须为正数）给出 `latencyShortSatisfied`/`latencyLongSatisfied`，并汇总 `allSatisfied`。这是固定标定上限与实测值的对照，回放到达时间仍不是产品 SLO。

无 Metal 设备的平台用同一套 `native/network.hpp` 构建两个可移植 C++17 二进制：`network_sim`（FP32 逐层内核、独立 FP64 参考、故障注入、JSONL `ref` 模式）与 `network_layout`（按 service 的扁平 scratch 偏移与 9 pass 顺序在 CPU 上走查，校验区域不重叠、行不串读、staging 只读）。

## 验证与候选状态

`npm run test:all` 覆盖：
- 手算矩阵、输入敏感性、重复执行、单元素/尾部、固定 seed、非法形状（`native/test-cpu.cpp`，ASan/UBSan）；
- 多层网络：隐藏层宽度变化、末批不足整批（1/7/13/17/31/32 等）、单请求与批处理结果一致（行不串读）、同输入重试按位一致、残差随原输入变化、9 个 pass 边界逐一注入故障且失败后下一批恢复、层间工作集峰值不超容量（`scripts/test-network.py` + `native/network_sim.cpp`，ASan/UBSan）；
- service 的扁平 scratch 偏移与 9 pass 顺序在 CPU 上按真实布局走查（`native/network_layout.cpp`，ASan/UBSan）；
- Metal 服务（仅 macOS）：流式响应、身份与 double 参考数值、短/长批 p95 与工作集界限、末批、`--fail-pass` 整批失败无半成品、突发/稀疏回放、摘要与输入摘要的批大小无关性（`scripts/test-service.py`）；
- CPU/Metal GEMM 基线差分（`scripts/test-native.py`）与前端类型/报告契约/构建。

无 Metal 设备的平台跳过 Metal 用例（脚本打印 skip，不算通过也不算失败），可移植网络与布局用例在任何 C++17 平台执行。
