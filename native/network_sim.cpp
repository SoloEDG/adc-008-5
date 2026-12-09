// Portable host twin of the multi-layer service.
//   network_sim selftest            exhaustive correctness/isolation checks
//   network_sim inject <pass> <m>   failing batch at pass 0..8, then recovery
//   network_sim ref                 JSONL stdin -> result lines + report
//
// The ref mode intentionally uses a small hand-rolled JSON scanner rather than
// any platform framework so the same binary runs on Linux CI and macOS.
#include "network.hpp"
#include <cassert>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <set>
#include <string>

using namespace nn;

namespace {

bool validId(const std::string& s) {
  if (s.empty() || s.size() > 80) return false;
  for (unsigned char c : s)
    if (!std::isalnum(c) && c != '-' && c != '_') return false;
  return true;
}

// --- strict-enough JSON scanning for the flat {"id":..,"vector":[..]} shape ---
struct JsonLine {
  std::string id;
  std::vector<float> vec;
  bool ok = false;
  std::string reason;
};

void skipWs(const std::string& s, size_t& i) {
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
}
bool scanString(const std::string& s, size_t& i, std::string& out) {
  if (i >= s.size() || s[i] != '"') return false;
  ++i;
  out.clear();
  while (i < s.size() && s[i] != '"') {
    if (s[i] == '\\') return false; // no escapes needed for request ids
    out.push_back(s[i++]);
  }
  if (i >= s.size()) return false;
  ++i;
  return true;
}
bool scanNumber(const std::string& s, size_t& i, float& out) {
  size_t start = i;
  if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
  bool digit = false;
  while (i < s.size() && std::isdigit((unsigned char)s[i])) { digit = true; ++i; }
  if (i < s.size() && s[i] == '.') {
    ++i;
    while (i < s.size() && std::isdigit((unsigned char)s[i])) { digit = true; ++i; }
  }
  if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
    bool edigit = false;
    while (i < s.size() && std::isdigit((unsigned char)s[i])) { edigit = true; ++i; }
    if (!edigit) return false;
  }
  if (!digit) return false;
  std::string token = s.substr(start, i - start);
  // JSON never contains NaN/Infinity literals.
  for (char c : token)
    if (std::isalpha((unsigned char)c)) return false;
  char* end = nullptr;
  double v = std::strtod(token.c_str(), &end);
  if (end != token.c_str() + token.size()) return false;
  if (!std::isfinite(v)) return false;
  out = float(v);
  return true;
}

JsonLine parseLine(const std::string& line) {
  JsonLine j;
  size_t i = 0;
  skipWs(line, i);
  if (i >= line.size() || line[i] != '{') { j.reason = "invalid_json"; return j; }
  ++i;
  bool sawId = false, sawVec = false;
  skipWs(line, i);
  if (i < line.size() && line[i] == '}') { j.reason = "invalid_request"; return j; }
  for (;;) {
    skipWs(line, i);
    std::string key;
    if (!scanString(line, i, key)) { j.reason = "invalid_json"; return j; }
    skipWs(line, i);
    if (i >= line.size() || line[i] != ':') { j.reason = "invalid_json"; return j; }
    ++i;
    skipWs(line, i);
    if (key == "id") {
      if (sawId || !scanString(line, i, j.id)) { j.reason = "invalid_request"; return j; }
      sawId = true;
    } else if (key == "vector") {
      if (sawVec || i >= line.size() || line[i] != '[') {
        j.reason = "invalid_request"; return j;
      }
      ++i;
      sawVec = true;
      skipWs(line, i);
      if (i < line.size() && line[i] == ']') { ++i; }
      else {
        for (;;) {
          skipWs(line, i);
          float v;
          if (!scanNumber(line, i, v)) { j.reason = "invalid_request"; return j; }
          j.vec.push_back(v);
          skipWs(line, i);
          if (i < line.size() && line[i] == ',') { ++i; continue; }
          if (i < line.size() && line[i] == ']') { ++i; break; }
          j.reason = "invalid_json"; return j;
        }
      }
    } else {
      j.reason = "invalid_request"; return j;
    }
    skipWs(line, i);
    if (i < line.size() && line[i] == ',') { ++i; continue; }
    if (i < line.size() && line[i] == '}') { ++i; break; }
    j.reason = "invalid_json"; return j;
  }
  skipWs(line, i);
  if (i != line.size()) { j.reason = "invalid_json"; return j; }
  if (!sawId || !sawVec) { j.reason = "invalid_request"; return j; }
  j.ok = true;
  return j;
}

std::vector<float> makeInput(size_t variant, size_t k) {
  // Deterministic, sign-mixed inputs; a few special shapes added by caller.
  float v = float(int((variant * 31 + k * 17) % 199) - 99) / 33.f;
  return {v};
}

void checkAgainstReference(const NetworkModel& model,
                           const std::vector<std::vector<float>>& rows,
                           const std::vector<std::vector<float>>& got) {
  assert(got.size() == rows.size());
  for (size_t r = 0; r < rows.size(); ++r) {
    auto ref = referenceForward(model, rows[r].data());
    assert(ref.size() == kOutput && got[r].size() == kOutput);
    for (size_t n = 0; n < kOutput; ++n) {
      double err = std::abs(double(got[r][n]) - double(ref[n]));
      assert(err <= 1e-4 * (1.0 + std::abs(double(ref[n]))));
    }
  }
}

int selftest() {
  const NetworkModel a, b;
  assert(a.w0 == b.w0 && a.b4 == b.b4); // fixed-seed determinism
  NetworkRunner runner(32);

  // Tail-heavy and threadgroup-unfriendly batch sizes across one reused
  // workspace, including full, partial and single-row batches.
  const size_t sizes[] = {1, 2, 3, 4, 5, 7, 8, 13, 16, 17, 31, 32};
  size_t variant = 0;
  for (size_t m : sizes) {
    std::vector<std::vector<float>> rows;
    for (size_t r = 0; r < m; ++r) {
      std::vector<float> x(kInput);
      for (size_t k = 0; k < kInput; ++k) x[k] = makeInput(variant, k)[0];
      ++variant;
      rows.push_back(x);
    }
    // Special vectors exercise zeros, negatives and magnitude tails.
    rows[0] = std::vector<float>(kInput, 0.f);
    rows[m - 1] = std::vector<float>(kInput, -7.5f);
    auto got = runner.forwardBatch(a, rows);
    checkAgainstReference(a, rows, got);

    // Each request must read only its own per-row region: compare against a
    // single-row run, proving no strided read of the previous layer of another
    // request (including width-48/72 tail rows).
    for (size_t r = 0; r < m; ++r) {
      NetworkRunner solo(1);
      auto one = solo.forwardBatch(a, {rows[r]});
      assert(one[0] == got[r]);
    }
  }

  // Retry semantics: identical payloads, separate batches, bit-identical
  // outputs even after different requests reused the workspace in between.
  std::vector<float> probe(kInput);
  for (size_t k = 0; k < kInput; ++k) probe[k] = makeInput(9001, k)[0];
  auto first = runner.forwardBatch(a, {probe});
  runner.forwardBatch(a, {std::vector<float>(kInput, 3.25f)});
  runner.forwardBatch(a, {std::vector<float>(kInput, -9.f)});
  auto retry = runner.forwardBatch(a, {probe});
  assert(first[0] == retry[0]);

  // Input sensitivity: the residual must stay tied to the request's own
  // original input. One changed component must change the final result.
  auto perturbed = probe;
  perturbed[7] += 0.125f;
  auto other = runner.forwardBatch(a, {perturbed});
  assert(other[0] != first[0]);
  // Zero input keeps a deterministic bias-only answer, not an empty answer.
  auto zeros = runner.forwardBatch(a, {std::vector<float>(kInput, 0.f)});
  checkAgainstReference(a, {std::vector<float>(kInput, 0.f)}, zeros);

  // Failure at every layer boundary publishes nothing and never poisons the
  // next batch. Workspace peak always stays inside the structural budget.
  for (int pass = 0; pass < NetworkRunner::kPassCount; ++pass) {
    NetworkRunner fragile(16, pass);
    std::vector<std::vector<float>> rows(11, std::vector<float>(kInput, 0.4f));
    bool threw = false;
    try { (void)fragile.forwardBatch(a, rows); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    auto recovered = fragile.forwardBatch(a, rows);
    checkAgainstReference(a, rows, recovered);
    assert(fragile.interLayerPeakBytes() <=
           fragile.interLayerCapacityBytes());
  }
  assert(runner.interLayerPeakBytes() == runner.interLayerCapacityBytes());
  assert(runner.interLayerCapacityBytes() == interLayerBytesFor(32));

  // Validation surface.
  bool caught = false;
  try { runner.forwardBatch(a, {}); }
  catch (const std::invalid_argument&) { caught = true; }
  assert(caught);
  caught = false;
  try {
    std::vector<std::vector<float>> big(33, std::vector<float>(kInput, 0.f));
    runner.forwardBatch(a, big);
  } catch (const std::invalid_argument&) { caught = true; }
  assert(caught);
  caught = false;
  try {
    auto bad = std::vector<float>(kInput, 1.f);
    bad[3] = std::numeric_limits<float>::quiet_NaN();
    runner.forwardBatch(a, {bad});
  } catch (const std::invalid_argument&) { caught = true; }
  assert(caught);
  caught = false;
  try { NetworkRunner bad(0); }
  catch (const std::invalid_argument&) { caught = true; }
  assert(caught);
  caught = false;
  try { NetworkRunner bad(8, NetworkRunner::kPassCount); }
  catch (const std::invalid_argument&) { caught = true; }
  assert(caught);
  std::cout << "network selftest passed: "
            << "64->48->72->64 residual ->32, tail batches, retries, "
               "failures and working-set budget\n";
  return 0;
}

int injectMode(int argc, char** argv) {
  if (argc < 4) { std::cerr << "usage: network_sim inject <pass> <batch>\n"; return 1; }
  int pass = std::stoi(argv[2]);
  size_t m = std::stoul(argv[3]);
  NetworkModel model;
  NetworkRunner fragile(32, pass);
  std::vector<std::vector<float>> rows(m, std::vector<float>(kInput, 0.4f));
  bool threw = false;
  try { (void)fragile.forwardBatch(model, rows); }
  catch (const std::runtime_error& e) {
    threw = true;
    std::cout << "{\"type\":\"failure\",\"reason\":\"" << e.what() << "\"}\n";
  }
  if (!threw) { std::cerr << "expected injected failure did not fire\n"; return 1; }
  auto recovered = fragile.forwardBatch(model, rows);
  checkAgainstReference(model, rows, recovered);
  std::cout << "{\"type\":\"recovered\",\"batch\":" << m
            << ",\"rowsVerified\":" << recovered.size() << "}\n";
  return 0;
}

int refMode() {
  NetworkModel model;
  NetworkRunner runner(32);
  std::set<std::string> seen;
  size_t accepted = 0, rejected = 0, completed = 0;
  double maxError = 0;
  std::string line;
  std::vector<std::vector<float>> pending;
  std::vector<std::string> pendingIds;
  auto flushBatch = [&]() {
    if (pending.empty()) return;
    auto got = runner.forwardBatch(model, pending);
    for (size_t r = 0; r < got.size(); ++r) {
      auto ref = referenceForward(model, pending[r].data());
      for (size_t n = 0; n < kOutput; ++n) {
        double err = std::abs(double(got[r][n]) - double(ref[n])) /
                     (1.0 + std::abs(double(ref[n])));
        maxError = std::max(maxError, err);
      }
      std::cout << "{\"type\":\"result\",\"id\":\"" << pendingIds[r]
                << "\",\"status\":\"completed\",\"output\":[";
      for (size_t n = 0; n < kOutput; ++n) {
        if (n) std::cout << ',';
        std::cout << got[r][n];
      }
      std::cout << "]}\n";
      ++completed;
    }
    pending.clear();
    pendingIds.clear();
  };
  while (std::getline(std::cin, line)) {
    JsonLine j = parseLine(line);
    if (!j.ok) {
      ++rejected;
      std::cout << "{\"type\":\"reject\",\"id\":\"\",\"reason\":\"" << j.reason
                << "\"}\n";
      continue;
    }
    if (!validId(j.id)) {
      ++rejected;
      std::cout << "{\"type\":\"reject\",\"id\":\"\",\"reason\":\"invalid_id\"}\n";
      continue;
    }
    if (j.vec.size() != kInput) {
      ++rejected;
      std::cout << "{\"type\":\"reject\",\"id\":\"" << j.id
                << "\",\"reason\":\"invalid_vector_length\"}\n";
      continue;
    }
    if (seen.count(j.id)) {
      ++rejected;
      std::cout << "{\"type\":\"reject\",\"id\":\"" << j.id
                << "\",\"reason\":\"duplicate_id\"}\n";
      continue;
    }
    seen.insert(j.id);
    pendingIds.push_back(j.id);
    pending.push_back(std::move(j.vec));
    ++accepted;
    if (pending.size() == 32) flushBatch();
  }
  flushBatch();
  size_t limit = runner.interLayerCapacityBytes();
  std::cout << "{\"type\":\"report\",\"mode\":\"ref\",\"accepted\":" << accepted
            << ",\"rejected\":" << rejected << ",\"completed\":" << completed
            << ",\"failed\":0,\"maxScaledError\":" << maxError
            << ",\"interLayerCapacityBytes\":" << limit
            << ",\"interLayerPeakBytes\":" << runner.interLayerPeakBytes()
            << ",\"interLayerLimitBytes\":" << limit
            << ",\"boundSatisfied\":"
            << (runner.interLayerPeakBytes() <= limit ? "true" : "false")
            << "}\n";
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  try {
    std::string mode = argc > 1 ? argv[1] : "selftest";
    if (mode == "selftest") return selftest();
    if (mode == "inject") return injectMode(argc, argv);
    if (mode == "ref") return refMode();
    std::cerr << "unknown mode: " << mode << "\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
