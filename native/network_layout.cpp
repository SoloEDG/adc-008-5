// Host-side walk of the exact Metal scratch layout and dispatch sequence used
// by native/service.mm. The GPU version binds one flat scratch buffer at
// offsets offH0/offH1/offH2/offY and a separate output buffer; this file
// performs the same nine passes into the same flat layout on the CPU so the
// offset arithmetic, row disjointness and read-only residual staging are
// machine-checked on platforms without Metal.
#include "network.hpp"
#include <cassert>
#include <iostream>
#include <vector>

using namespace nn;

namespace {

// Mirrors the Metal service's flat scratch allocation.
struct ScratchLayout {
  size_t cap;
  size_t offH0, offH1, offH2, offY, offO, total;
  explicit ScratchLayout(size_t maxBatch)
      : cap(maxBatch), offH0(0), offH1(maxBatch * kWidth0),
        offH2(offH1 + maxBatch * kWidth1), offY(offH2 + maxBatch * kWidth2),
        offO(offY + maxBatch * kInput),
        total(offO + maxBatch * kOutput) {}
};

void gemmRegion(const std::vector<float>& flat, size_t aOff, size_t k, size_t n,
                const std::vector<float>& w, std::vector<float>& dst,
                size_t dstOff, size_t m) {
  for (size_t r = 0; r < m; ++r)
    for (size_t c = 0; c < n; ++c) {
      float acc = 0.f;
      for (size_t t = 0; t < k; ++t)
        acc += flat[aOff + r * k + t] * w[t * n + c];
      dst[dstOff + r * n + c] = acc;
    }
}
void actRegion(std::vector<float>& flat, size_t off, size_t n, size_t m,
               const std::vector<float>& bias) {
  for (size_t r = 0; r < m; ++r)
    for (size_t c = 0; c < n; ++c) {
      size_t p = off + r * n + c;
      flat[p] = std::max(0.f, flat[p] + bias[c]);
    }
}

} // namespace

int main() {
  const size_t cap = 16;
  const NetworkModel model;
  const ScratchLayout L(cap);
  // The service's scratch byte length must equal this flat float capacity.
  assert(L.total * sizeof(float) == interLayerBytesFor(cap));
  // Region windows must never overlap inside the flat buffer.
  auto endOf = [&](size_t off, size_t width) { return off + cap * width; };
  assert(endOf(L.offH0, kWidth0) <= L.offH1);
  assert(endOf(L.offH1, kWidth1) <= L.offH2);
  assert(endOf(L.offH2, kWidth2) <= L.offY);
  assert(endOf(L.offY, kInput) <= L.offO);
  assert(endOf(L.offO, kOutput) <= L.total);

  // A tail-sized batch (11 < cap) plus a full batch reuse the same resident
  // buffers, exactly as the worker does for successive service batches.
  for (size_t m : {size_t(11), size_t(16), size_t(1)}) {
    std::vector<std::vector<float>> rows(m, std::vector<float>(kInput));
    for (size_t r = 0; r < m; ++r)
      for (size_t k = 0; k < kInput; ++k)
        rows[r][k] = float(int((r * 31 + k * 17) % 199) - 99) / 33.f;

    std::vector<float> staging(cap * kInput, 0.f); // GPU staging buffer
    std::vector<float> flat(L.total, 0.f);         // GPU scratch buffer
    std::vector<float> out(cap * kOutput, 0.f);    // GPU output buffer
    for (size_t r = 0; r < m; ++r)
      std::copy(rows[r].begin(), rows[r].end(),
                staging.begin() + r * kInput);

    // Passes 0..8, same order and buffer bindings as the Metal encoders.
    gemmRegion(staging, 0, kInput, kWidth0, model.w0, flat, L.offH0, m);      // 0
    actRegion(flat, L.offH0, kWidth0, m, model.b0);                           // 1
    gemmRegion(flat, L.offH0, kWidth0, kWidth1, model.w1, flat, L.offH1, m);  // 2
    actRegion(flat, L.offH1, kWidth1, m, model.b1);                           // 3
    gemmRegion(flat, L.offH1, kWidth1, kWidth2, model.w2, flat, L.offH2, m);  // 4
    actRegion(flat, L.offH2, kWidth2, m, model.b2);                           // 5
    for (size_t r = 0; r < m; ++r)                                            // 6 residual
      for (size_t c = 0; c < kInput; ++c) {
        size_t p = r * kInput + c;
        flat[L.offY + p] =
            std::max(0.f, flat[L.offH2 + p] + staging[p] + model.b3[c]);
      }
    gemmRegion(flat, L.offY, kInput, kOutput, model.w3, out, 0, m);           // 7
    actRegion(out, 0, kOutput, m, model.b4);                                  // 8

    // Staging is untouched by every pass: residual read the original input.
    for (size_t r = 0; r < m; ++r)
      for (size_t k = 0; k < kInput; ++k)
        assert(staging[r * kInput + k] == rows[r][k]);

    for (size_t r = 0; r < m; ++r) {
      auto ref = referenceForward(model, rows[r].data());
      for (size_t n = 0; n < kOutput; ++n) {
        double err = std::abs(double(out[r * kOutput + n]) - double(ref[n]));
        assert(err <= 1e-4 * (1.0 + std::abs(double(ref[n]))));
      }
    }
  }
  std::cout << "dispatch layout walk passed: flat scratch offsets, tail "
               "batches, disjoint rows and read-only residual staging\n";
  return 0;
}
