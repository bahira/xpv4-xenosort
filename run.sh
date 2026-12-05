#!/usr/bin/env bash
set -e
cd /mnt/c/Users/Yuri/Documents/xeno-repos/xpv4-xenosort
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_xenosort.c -o /tmp/xs_rel -lm
echo "==== 1M, strong signal STR=14.70 ===="
STR=14.70 OMP_NUM_THREADS=2 /tmp/xs_rel
echo "==== 1M, mid signal STR=6.00 ===="
STR=6.00 OMP_NUM_THREADS=2 /tmp/xs_rel
