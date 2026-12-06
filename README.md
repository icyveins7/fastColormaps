# fastColormaps

## Run the sweep

Release is the default. GCC and Clang build `lut_baseline` with `-O3 -march=native`. MSVC uses `/O2` and, on x86, `/arch:AVX2`. Fast-math is not enabled.

```bash
cmake -S . -B build
cmake --build build
./build/lut_baseline
```

With no argument, the benchmark times every index stage into every colour stage, plus memcpy, from 4,096 to 67,108,864 pixels. `./build/lut_baseline <number_of_pixels>` times one size.

## Measurements

This run is `./build/lut_baseline` on 6 December 2026 in the cloud environment that built this branch, GCC 13.3, Release flags above. It is not a result from a local machine.

The CPU is a virtualised Intel Xeon, family 6, model 207, stepping 2, microcode `0x1`, with AVX2. `lscpu` reports 192 KiB L1 data, 8 MiB L2, and 320 MiB L3. Gather data sampling (Downfall/GDS) is "Not affected", so `vpgatherdd` is not paying that mitigation. The other vulnerability files are mostly "Not affected"; speculative store bypass, Spectre v1, Spectre v2, and TSX async abort report mitigations.

`divlut` and `reclut` are scalar indexes into a scalar LUT. `divgen` and `recgen` are those indexes into the scalar general gradient. `recgat` and `recvgn` feed a reciprocal scalar index into AVX2 gather and AVX2 general colour. `vidxlt` and `vidxgn` feed an AVX2 index into the scalar LUT and scalar general colour. `gather`, `genavx`, and `exavx` are the pure AVX2 paths. Mixed, grey, swing, and example palettes matched the scalar LUT reference for every combination, including tails shorter than eight pixels.

Compiled with `-O3 -march=native`, the scalar LUT pipelines contain no XMM or YMM instructions. The scalar general-gradient pipelines were autovectorised (`vpmulld`, `vpaddd`, packed stores). The dividing example-palette pipeline uses XMM; the reciprocal example pipeline uses YMM. No vectorisation hints were added.

Against the previous pure-path numbers on this same machine, the refactor did not slow the scalar LUT or the pure AVX2 paths down in any lasting way. At 67 million pixels, `divlut` is 0.218 Gpix/s versus 0.225 before, `reclut` is 0.293 versus 0.236, `gather` is 1.484 versus 1.453, `genavx` is 1.057 versus 1.070, and `exavx` is 1.455 versus 1.424. In cache the pure AVX2 paths sit within about ten percent of the previous run (`gather` 3.50 versus 3.71 at 4 million pixels). The scalar general paths are faster than before (about 0.8 to 1.2 Gpix/s versus about 0.20) because the compiler now vectorises them; the earlier build suppressed that.

The gather still beats a division-free scalar lookup. `reclut` stays near 0.3 Gpix/s. Through 16 million pixels the gather holds about 3.5 to 4.8 Gpix/s, and at 67 million pixels it is 1.48 Gpix/s. Feeding the reciprocal scalar index into the gather (`recgat`) does not keep that speed: on the large random images it falls back to about 0.24 Gpix/s, so the scalar index is the bottleneck.

```
Average time per call (us) and throughput (Gpix/s).
divlut/reclut: scalar index (divide or reciprocal) into a scalar LUT.
divgen/recgen: those indexes into the scalar general gradient.
recgat/recvgn: reciprocal scalar index into AVX2 gather or AVX2 general.
vidxlt/vidxgn: AVX2 index into scalar LUT or scalar general.
gather/genavx/exavx: AVX2 index into gather, general, or example colour.
Timed gradient: R 16 to 240, G 220 to 10, B 80 flat, A 255 to 32.
Also checked: grey 30,30,30,255 to 200,200,200,255;
swing R 0 to 255, G 255 to 0, B 0 to 255, A 255 to 0; example palette.
Each pixel reads 4 input bytes and writes 4 output bytes (Gpix/s * 8 = GB/s).
  pixels    divlut_us  divlut_Gp/s    reclut_us  reclut_Gp/s    divgen_us  divgen_Gp/s    recgen_us  recgen_Gp/s    recgat_us  recgat_Gp/s    recvgn_us  recvgn_Gp/s    vidxlt_us  vidxlt_Gp/s    vidxgn_us  vidxgn_Gp/s    gather_us  gather_Gp/s    genavx_us  genavx_Gp/s     exavx_us   exavx_Gp/s    memcpy_us  memcpy_Gp/s
    4096         2.94        1.394         2.81        1.455         4.54        0.902         3.62        1.132         2.61        1.567         3.13        1.309         1.34        3.060         2.95        1.388         0.86        4.787         2.96        1.385         0.85        4.833         0.07       60.929
   16384        13.45        1.218        17.62        0.930        18.40        0.891        13.66        1.199        10.82        1.514        16.75        0.978         5.37        3.053        11.61        1.412         3.49        4.689        11.81        1.387         3.39        4.829         1.21       13.555
   65536       248.63        0.264       178.37        0.367        72.38        0.905        54.44        1.204       249.00        0.263       277.80        0.236        21.49        3.049        46.38        1.413        13.88        4.721        47.15        1.390        13.54        4.840         4.80       13.659
  262144      1075.20        0.244       823.49        0.318       292.55        0.896       218.26        1.201      1061.99        0.247      1055.01        0.248        87.65        2.991       192.74        1.360        58.97        4.446       190.36        1.377        60.91        4.303        28.10        9.330
 1048576      4296.14        0.244      3384.80        0.310      1164.10        0.901       885.17        1.185      4128.80        0.254      4285.62        0.245       351.65        2.982       750.66        1.397       257.25        4.076       757.01        1.385       252.31        4.156       244.72        4.285
 4194304     17374.90        0.241     13743.52        0.305      4681.65        0.896      3514.93        1.193     18247.67        0.230     20410.57        0.205      1676.63        2.502      3482.84        1.204      1196.86        3.504      3393.26        1.236      1198.00        3.501       980.55        4.277
16777216     71704.04        0.234     61312.16        0.274     19754.17        0.849     15167.40        1.106     69811.75        0.240     72905.80        0.230      6025.61        2.784     12489.64        1.343      4260.55        3.938     12233.02        1.371      4119.36        4.073      4053.20        4.139
67108864    308250.22        0.218    228650.59        0.293     82220.01        0.816     64328.45        1.043    275449.96        0.244    284208.64        0.236     49813.14        1.347     64182.98        1.046     45223.72        1.484     63477.18        1.057     46119.88        1.455     20348.97        3.298
general formula verified
mixed palette verified
grey palette verified
swing palette verified
example palette verified
memcpy verified
```
