# XPv4 XENO-SORT

**Restore locality on scrambled vectors before building the XPv4 index.**
SimHash on 20 Rademacher hyperplanes, binary-to-Gray code, then an O(N) 2-pass
10-bit radix sort that keeps `orig_id`. The sorted order makes each super-page
more homogeneous, so the bounding radius shrinks and far fewer chunks are
opened.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N = 1,048,576 vectors, 100% Fisher-Yates scrambled:

| signal | before | after sort | chunks before -> after | radius |
|---|---:|---:|---:|---:|
| strong (14.70) | 0.118 ms | 0.141 ms (**0.8x, slower**) | 1 -> 1 | 2.243 -> 0.501 |
| mid (6.00) | 14.324 ms | 3.161 ms (**4.5x**) | 65,536 -> 3,891 | 2.243 -> 0.501 |

The sort itself costs ~1.07 s here. The mid-signal gain is real and the radius
contraction reproduces the claimed `2.243 -> 0.501` exactly. The author's run
reported 8.0x at mid signal and 0.9x at strong signal; here it is 4.5x and 0.8x
(2 vs 8 cores).

## The strong-signal case is not a gain

At signal 14.70 the index already opens a single chunk without sorting, so
sorting only adds overhead: the measure is **0.8x (slower)** here and 0.9x in the
pasted output. The pasted table still put a check mark on that row. Sorting pays
off only when the signal is mid-strength and the unsorted index degenerates to
scanning everything.

## Honest limits

- The sort is an index-time cost (~1 s): it amortizes only after roughly 340
  queries at mid signal on this machine.
- At mid signal the retrieved *value* is poor (`cos_Sec = 0.166`); only the
  argmax id is exact. At strong signal the value is 0.99998.
- SimHash ordering is approximate: it improves locality, it does not guarantee
  the optimal grouping.
- The 8.0x figure is core- and data-dependent.

## Build and run

Linux or WSL (POSIX, AVX2 + FMA):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_xenosort.c -o xp_xenosort -lm
STR=14.70 ./xp_xenosort
STR=6.00  ./xp_xenosort
```

## License

MIT.
