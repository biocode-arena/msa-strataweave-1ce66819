#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
${CXX:-g++} -std=c++17 -O3 -march=native -fno-math-errno -fopenmp -DNDEBUG main.cpp -o strataweave
