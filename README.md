# fastColormaps

## Run the sweep

Release is the default. GCC and Clang build `lut_baseline` with `-O3 -march=native`. MSVC uses `/O2` and, on x86, `/arch:AVX2`. Fast-math is not enabled.

```bash
cmake -S . -B build
cmake --build build
./build/lut_baseline
```

With no argument, the benchmark times a scalar lookup, an AVX2 gather, a general scalar gradient, general AVX2, the example-palette AVX2 path, and memcpy from 4,096 to 67,108,864 pixels. `./build/lut_baseline <number_of_pixels>` times one size.

## Measurements

This run is `./build/lut_baseline` on 6 December 2026 in the cloud environment that built this branch: a virtualised Intel Xeon with AVX2, GCC 13.3, and the Release flags above. It is not a result from a local machine.

The timed gradient is red 16 to 240, green 220 to 10, blue held at 80, and alpha 255 to 32. `lut` is the scalar lookup. `gather` is an AVX2 gather from that table. `gen` is the scalar general gradient. `genavx` is the same gradient in explicit AVX2. `exavx` is the existing example-palette AVX2 path. A grey ramp and a full 0 to 255 swing were checked against their LUTs at every size, and so was this mixed gradient.

While the pixels fit in cache, general AVX2 stays near 1.1 Gpix/s. That beats the scalar lookup, which falls to about 0.18 Gpix/s, and loses to both the gather and the example-palette AVX2 path, which stay around 3.2 to 3.9 Gpix/s. At 67 million pixels, general AVX2 is 0.97 Gpix/s. The gather is 1.40 Gpix/s and the example path is 1.39 Gpix/s, so both lookups stay ahead once the arrays are far outside the cache. The scalar lookup remains near 0.18 Gpix/s.

```
Average time per call (us) and throughput (Gpix/s).
lut: scalar lookup. gather: AVX2 gather lookup.
gen: scalar general gradient. genavx: AVX2 general gradient.
exavx: existing example-palette AVX2 path.
Timed gradient: R 16 to 240, G 220 to 10, B 80 flat, A 255 to 32.
Also checked: grey 30,30,30,255 to 200,200,200,255;
swing R 0 to 255, G 255 to 0, B 0 to 255, A 255 to 0.
Each pixel reads 4 input bytes and writes 4 output bytes (Gpix/s * 8 = GB/s).
    pixels         lut_us     lut_Gpix/s      gather_us  gather_Gpix/s         gen_us     gen_Gpix/s      genavx_us  genavx_Gpix/s       exavx_us   exavx_Gpix/s      memcpy_us  memcpy_Gpix/s
      4096           5.94          0.689           1.24          3.308          14.06          0.291           3.52          1.165           1.04          3.924           0.08         49.710
     16384          42.83          0.383           4.62          3.544          67.76          0.242          14.63          1.120           4.20          3.902           1.51         10.867
     65536         305.50          0.215          18.20          3.601         387.70          0.169          57.52          1.139          16.91          3.876           5.96         10.995
    262144        1390.20          0.189          75.08          3.492        1691.00          0.155         231.11          1.134          68.69          3.816          40.83          6.421
   1048576        5708.70          0.184         356.77          2.939        6832.45          0.153         962.72          1.089         320.21          3.275         299.71          3.499
   4194304       23078.97          0.182        1314.02          3.192       26640.69          0.157        3697.69          1.134        1269.68          3.303        1150.42          3.646
  16777216       92618.74          0.181       10936.17          1.534      111926.21          0.150       17432.71          0.962        7105.21          2.361        4589.92          3.655
  67108864      364641.04          0.184       47952.84          1.399      437833.60          0.153       68951.20          0.973       48226.50          1.392       22233.45          3.018
general formula verified
mixed palette verified
grey palette verified
swing palette verified
example avx2 colours verified
memcpy verified
```
