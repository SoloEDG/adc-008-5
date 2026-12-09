#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
SANITIZER_CXX="${CXX:-c++}"
npm run build:native
# Portable multi-layer network: correctness, isolation, retry and failure
# semantics run on every platform with no GPU dependency.
python3 scripts/test-network.py
"$SANITIZER_CXX" -std=c++17 -O1 -g -fsanitize=address,undefined native/network_sim.cpp -o native/network_sim_asan
./native/network_sim_asan selftest
rm -f native/network_sim_asan
"$SANITIZER_CXX" -std=c++17 -O1 -g -fsanitize=address,undefined native/network_layout.cpp -o native/network_layout_asan
./native/network_layout_asan
rm -f native/network_layout_asan
if [ "$(uname -s)" = "Darwin" ]; then
  python3 scripts/test-native.py
  python3 scripts/test-service.py
else
  echo "skip Metal service tests on $(uname -s); covered by network_sim/layout here and on macOS CI" >&2
fi
"$SANITIZER_CXX" -std=c++17 -O1 -g -fsanitize=address,undefined native/test-cpu.cpp -o native/test-cpu
./native/test-cpu
npm run typecheck
npm test
npm run build
