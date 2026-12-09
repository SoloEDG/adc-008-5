#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
# Portable multi-layer network twin builds on every platform with a C++17
# compiler; the Metal binaries additionally need macOS Foundation/Metal.
c++ -std=c++17 -O3 -fno-fast-math native/network_sim.cpp -o native/network_sim
c++ -std=c++17 -O3 -fno-fast-math native/network_layout.cpp -o native/network_layout
case "$(uname -s)" in
  Darwin)
    clang++ -std=c++17 -O3 -fno-fast-math -fobjc-arc -framework Foundation -framework Metal native/bench.mm -o native/bench
    clang++ -std=c++17 -O3 -fno-fast-math -fobjc-arc -framework Foundation -framework Metal native/service.mm -o native/service
    ;;
  *)
    echo "skip Metal bench/service (requires macOS); native/network_sim built" >&2
    ;;
esac
