# fastColormaps

## Run the sweep

Release is the default. GCC and Clang build `lut_baseline` with `-O3 -march=native`. MSVC uses `/O2` and, on x86, `/arch:AVX2`. Fast-math is not enabled.

```bash
cmake -S . -B build
cmake --build build
./build/lut_baseline
```

With no argument, the benchmark times lookup, direct calculation, a scalar reciprocal, explicit AVX2, and memcpy from 4,096 to 67,108,864 pixels. `./build/lut_baseline <number_of_pixels>` times one size.

## Measurements

This run is `./build/lut_baseline` on 3 December 2026 in the cloud environment that built this branch: a virtualised Intel Xeon with AVX2, GCC 13.3, and the Release flags above. It is not a result from a local machine.

`recip` keeps the scalar loop and replaces the level-span division with a reciprocal multiply. That loop is left scalar so it does not pick up autovectorisation. `avx2` is the explicit AVX2 path, eight pixels at a time. GCC also turns the inlined direct division into a multiply, so the two scalar columns stay close. The AVX2 column is the gain from doing that arithmetic on eight pixels at once.

Direct colours matched the lookup table. Reciprocal and AVX2 colours matched the direct colours at every size in the sweep, and for every `int32` input.

```
Average time per call (us) and throughput (Gpix/s).
recip: scalar loop, level-span division replaced by a reciprocal multiply.
avx2: explicit AVX2 direct colours, 8 pixels at a time.
Each pixel reads 4 input bytes and writes 4 output bytes (Gpix/s * 8 = GB/s).
    pixels         lut_us     lut_Gpix/s      direct_us  direct_Gpix/s       recip_us   recip_Gpix/s        avx2_us    avx2_Gpix/s      memcpy_us  memcpy_Gpix/s
      4096           3.52          1.163           3.35          1.222           3.58          1.145           0.84          4.866           0.07         61.052
     16384          50.55          0.324          34.84          0.470          53.75          0.305           3.40          4.823           1.24         13.265
     65536         243.58          0.269         244.91          0.268         259.86          0.252          14.90          4.399           4.93         13.302
    262144        1046.14          0.251        1048.63          0.250        1064.19          0.246          59.71          4.391          31.83          8.236
   1048576        4165.13          0.252        5177.43          0.203        4853.86          0.216         284.98          3.680         245.26          4.275
   4194304       17036.14          0.246       17439.86          0.241       17053.34          0.246        1154.78          3.632        1050.15          3.994
  16777216       72787.63          0.230       72610.16          0.231       68773.65          0.244        4538.67          3.697        3942.30          4.256
  67108864      286717.84          0.234      285964.05          0.235      279147.72          0.240       45203.61          1.485       16126.82          4.161
direct colours verified
reciprocal colours verified
avx2 colours verified
memcpy verified
```
