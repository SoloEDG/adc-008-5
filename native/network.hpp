#pragma once
// Portable C++17 multi-layer inference network used by both the Metal service
// (service.mm) and the host-side simulator/tests. No platform headers here.
//
// Topology (fixed; hidden widths deliberately vary and are not all multiples
// of the GPU threadgroup width, so tail threads/rows are exercised):
//
//   x  (64)
//   h0 = relu(x  W0 + b0)        W0: 64 x 48
//   h1 = relu(h0 W1 + b1)        W1: 48 x 72
//   h2 = relu(h1 W2 + b2)        W2: 72 x 64
//   y  = relu(h2 + x + b3)       residual against the SAME request's original
//                                input (staging is never overwritten)
//   o  = relu(y  W3 + b4)        W3: 64 x 32      -> final 32 outputs
//
// The runner keeps one reusable workspace sized for the configured maximum
// batch. Every pass fully overwritten its destination before any consumer
// reads it, so a failed batch can never leak partial data into a later one.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace nn {

inline constexpr size_t kInput = 64;
inline constexpr size_t kWidth0 = 48;
inline constexpr size_t kWidth1 = 72;
inline constexpr size_t kWidth2 = 64; // residual stream width, equals kInput
inline constexpr size_t kOutput = 32;
inline constexpr uint32_t kSeed = 20261209;
// One float per request row for every layer-to-layer buffer.
inline constexpr size_t kInterLayerPerRow =
    kWidth0 + kWidth1 + kWidth2 + kInput + kOutput; // 280

inline float nextValue(uint32_t& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return float(int(state % 2001) - 1000) / 1000.f;
}

struct NetworkModel {
  std::vector<float> w0, b0, w1, b1, w2, b2, b3, w3, b4;
  explicit NetworkModel(uint32_t seed = kSeed) {
    uint32_t state = seed;
    auto fill = [&](std::vector<float>& v) {
      for (float& x : v) x = nextValue(state);
    };
    w0.resize(kInput * kWidth0);   fill(w0);
    b0.resize(kWidth0);            fill(b0);
    w1.resize(kWidth0 * kWidth1);  fill(w1);
    b1.resize(kWidth1);            fill(b1);
    w2.resize(kWidth1 * kWidth2);  fill(w2);
    b2.resize(kWidth2);            fill(b2);
    b3.resize(kInput);             fill(b3); // residual bias
    w3.resize(kInput * kOutput);   fill(w3);
    b4.resize(kOutput);            fill(b4);
  }
  size_t weightBytes() const {
    return (w0.size() + b0.size() + w1.size() + b1.size() + w2.size() +
            b2.size() + b3.size() + w3.size() + b4.size()) * sizeof(float);
  }
};

// Independent FP64 accumulation reference. Returns the final layer only;
// intermediate activations never cross the service boundary.
inline std::vector<float> referenceForward(const NetworkModel& m,
                                           const float* x) {
  std::vector<double> h0(kWidth0), h1(kWidth1), h2(kWidth2), y(kInput);
  for (size_t n = 0; n < kWidth0; ++n) {
    double acc = m.b0[n];
    for (size_t k = 0; k < kInput; ++k) acc += double(x[k]) * m.w0[k * kWidth0 + n];
    h0[n] = std::max(0., acc);
  }
  for (size_t n = 0; n < kWidth1; ++n) {
    double acc = m.b1[n];
    for (size_t k = 0; k < kWidth0; ++k) acc += h0[k] * m.w1[k * kWidth1 + n];
    h1[n] = std::max(0., acc);
  }
  for (size_t n = 0; n < kWidth2; ++n) {
    double acc = m.b2[n];
    for (size_t k = 0; k < kWidth1; ++k) acc += h1[k] * m.w2[k * kWidth2 + n];
    h2[n] = std::max(0., acc);
  }
  for (size_t n = 0; n < kInput; ++n)
    y[n] = std::max(0., h2[n] + double(x[n]) + m.b3[n]);
  std::vector<float> out(kOutput);
  for (size_t n = 0; n < kOutput; ++n) {
    double acc = m.b4[n];
    for (size_t k = 0; k < kInput; ++k) acc += y[k] * m.w3[k * kOutput + n];
    out[n] = float(std::max(0., acc));
  }
  return out;
}

inline size_t interLayerBytesFor(size_t batchRows) {
  return batchRows * kInterLayerPerRow * sizeof(float);
}

// FP32 runner mirroring the Metal pass-for-pass semantics. Each GEMM is its
// own zero-initialised accumulation pass followed by a bias+ReLU pass, exactly
// like the GPU encoders. failBeforePass (0..8) injects a one-shot device-style
// failure before that pass of the NEXT batch: the call throws and publishes no
// outputs, the fault clears, and the following batch runs normally on the same
// workspace to prove failed batches cannot poison later requests.
class NetworkRunner {
  size_t cap_;
  int failBeforePass_;
  std::vector<float> staging_, h0_, h1_, h2_, y_, o_;
  size_t peakBytes_ = 0;

  static void gemm(const std::vector<float>& a, size_t m, size_t k, size_t n,
                   const std::vector<float>& w, std::vector<float>& dst) {
    for (size_t r = 0; r < m; ++r)
      for (size_t c = 0; c < n; ++c) {
        float acc = 0.f;
        for (size_t t = 0; t < k; ++t)
          acc += a[r * k + t] * w[t * n + c];
        dst[r * n + c] = acc;
      }
  }
  static void biasRelu(std::vector<float>& v, size_t m, size_t n,
                       const std::vector<float>& bias) {
    for (size_t r = 0; r < m; ++r)
      for (size_t c = 0; c < n; ++c) {
        size_t p = r * n + c;
        v[p] = std::max(0.f, v[p] + bias[c]);
      }
  }

 public:
  static constexpr int kPassCount = 9;
  NetworkRunner(size_t maxBatch, int failBeforePass = -1)
      : cap_(maxBatch), failBeforePass_(failBeforePass),
        staging_(maxBatch * kInput), h0_(maxBatch * kWidth0),
        h1_(maxBatch * kWidth1), h2_(maxBatch * kWidth2),
        y_(maxBatch * kInput), o_(maxBatch * kOutput) {
    if (maxBatch < 1 || maxBatch > 32)
      throw std::invalid_argument("maxBatch must be in 1..32");
    if (failBeforePass < -1 || failBeforePass >= kPassCount)
      throw std::invalid_argument("invalid failure injection point");
  }
  size_t maxBatch() const { return cap_; }
  size_t interLayerCapacityBytes() const { return interLayerBytesFor(cap_); }
  size_t interLayerPeakBytes() const { return peakBytes_; }

  std::vector<std::vector<float>> forwardBatch(
      const NetworkModel& model, const std::vector<std::vector<float>>& rows) {
    const size_t m = rows.size();
    if (m < 1 || m > cap_)
      throw std::invalid_argument("batch size outside runner capacity");
    for (const auto& x : rows) {
      if (x.size() != kInput)
        throw std::invalid_argument("vector must have 64 components");
      for (float v : x)
        if (!std::isfinite(v))
          throw std::invalid_argument("vector contains non-finite value");
    }
    peakBytes_ = std::max(peakBytes_, interLayerBytesFor(m));
    int pass = 0;
    auto checkpoint = [&]() {
      if (failBeforePass_ == pass) {
        failBeforePass_ = -1; // one-shot: recovery runs on this same workspace
        throw std::runtime_error("injected_device_failure_before_pass_" +
                                 std::to_string(pass));
      }
      ++pass;
    };
    // Pack inputs into private staging, mirroring the GPU input buffer. The
    // residual pass reads this copy; no kernel ever writes into it.
    for (size_t r = 0; r < m; ++r)
      std::copy(rows[r].begin(), rows[r].end(), staging_.begin() + r * kInput);

    checkpoint(); // 0: GEMM x -> h0
    gemm(staging_, m, kInput, kWidth0, model.w0, h0_);
    checkpoint(); // 1: bias+ReLU h0 in place
    biasRelu(h0_, m, kWidth0, model.b0);
    checkpoint(); // 2: GEMM h0 -> h1
    gemm(h0_, m, kWidth0, kWidth1, model.w1, h1_);
    checkpoint(); // 3: bias+ReLU h1
    biasRelu(h1_, m, kWidth1, model.b1);
    checkpoint(); // 4: GEMM h1 -> h2
    gemm(h1_, m, kWidth1, kWidth2, model.w2, h2_);
    checkpoint(); // 5: bias+ReLU h2
    biasRelu(h2_, m, kWidth2, model.b2);
    checkpoint(); // 6: residual y = relu(h2 + original x + b3)
    for (size_t r = 0; r < m; ++r)
      for (size_t c = 0; c < kInput; ++c) {
        size_t p = r * kInput + c;
        y_[p] = std::max(0.f, h2_[p] + staging_[p] + model.b3[c]);
      }
    checkpoint(); // 7: GEMM y -> o
    gemm(y_, m, kInput, kOutput, model.w3, o_);
    checkpoint(); // 8: bias+ReLU o
    biasRelu(o_, m, kOutput, model.b4);

    std::vector<std::vector<float>> out(m, std::vector<float>(kOutput));
    for (size_t r = 0; r < m; ++r)
      std::copy_n(o_.begin() + r * kOutput, kOutput, out[r].begin());
    return out;
  }
};

} // namespace nn
