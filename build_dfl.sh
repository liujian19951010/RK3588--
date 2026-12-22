#!/bin/bash
# Rebuild the C decode extension used by main.py (run on the RK3588 board).
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -funroll-loops -fopenmp -shared -fPIC dfl.c -o dfl_core.so -lm
python3 -m py_compile main.py
echo "build OK: $(ls -l dfl_core.so | awk '{print $5}') bytes"