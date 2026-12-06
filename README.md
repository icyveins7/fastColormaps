# fastColormaps

## Run the sweep

Release is the default. GCC and Clang build `lut_baseline` with `-O3 -march=native`. MSVC uses `/O2` and, on x86, `/arch:AVX2`. Fast-math is not enabled.

```bash
cmake -S . -B build
cmake --build build
./build/lut_baseline
```

With no argument, the benchmark times a dividing scalar lookup, a reciprocal scalar lookup, an AVX2 gather, dividing and reciprocal scalar gradients, general AVX2, the example-palette AVX2 path, and memcpy from 4,096 to 67,108,864 pixels. `./build/lut_baseline <number_of_pixels>` times one size.

## Measurements

This run is `./build/lut_baseline` on 6 December 2026 in the cloud environment that built this branch, GCC 13.3, Release flags above. It is not a result from a local machine.

The CPU is a virtualised Intel Xeon, family 6, model 207, stepping 2, microcode `0x1`, with AVX2. `lscpu` reports 192 KiB L1 data, 8 MiB L2, and 320 MiB L3. Gather data sampling (Downfall/GDS) is "Not affected", so `vpgatherdd` is not paying that mitigation. The other vulnerability files are mostly "Not affected"; speculative store bypass, Spectre v1, Spectre v2, and TSX async abort report mitigations.

`lutdiv` is the scalar lookup with a 64-bit index division. `lutrec` is the same scalar loop with the reciprocal index. `gather` is the AVX2 gather. `gendiv` and `genrec` are the scalar general gradient with those two index steps. `genavx` is the AVX2 general gradient. `exavx` is the example-palette AVX2 path. Grey and full-swing gradients were checked against their LUTs at every size, and so was the timed mixed gradient.

Replacing the index division barely moves the scalar lookup: `lutrec` stays near 0.24 Gpix/s and `lutdiv` near 0.23. The gather still wins. Through 16 million pixels (128 MiB of input plus output, inside the 320 MiB L3) it holds about 3.7 to 4.7 Gpix/s. At 67 million pixels (512 MiB, past L3) it falls to 1.45 Gpix/s, still about six times the division-free scalar lookup. The reciprocal scalar gradient is slightly slower than that lookup, about 0.21 Gpix/s, so a table load still beats four channel evaluations when both use the same index.

```
Average time per call (us) and throughput (Gpix/s).
lutdiv: scalar lookup, 64-bit index division, one pixel at a time.
lutrec: scalar lookup, reciprocal index, one pixel at a time.
gather: AVX2 gather lookup, reciprocal index.
gendiv: scalar general gradient, 64-bit index division.
genrec: scalar general gradient, reciprocal index.
genavx: AVX2 general gradient. exavx: example-palette AVX2.
Timed gradient: R 16 to 240, G 220 to 10, B 80 flat, A 255 to 32.
Also checked: grey 30,30,30,255 to 200,200,200,255;
swing R 0 to 255, G 255 to 0, B 0 to 255, A 255 to 0.
Each pixel reads 4 input bytes and writes 4 output bytes (Gpix/s * 8 = GB/s).
    pixels      lutdiv_us  lutdiv_Gpix/s      lutrec_us  lutrec_Gpix/s      gather_us  gather_Gpix/s      gendiv_us  gendiv_Gpix/s      genrec_us  genrec_Gpix/s      genavx_us  genavx_Gpix/s       exavx_us   exavx_Gpix/s      memcpy_us  memcpy_Gpix/s
      4096           5.41          0.757           4.36          0.940           0.93          4.417          11.67          0.351           9.31          0.440           2.99          1.370           0.88          4.652           0.07         59.589
     16384          51.95          0.315          53.78          0.305           3.53          4.643          73.17          0.224          71.00          0.231          11.77          1.392           3.48          4.715           1.26         13.045
     65536         265.61          0.247         252.25          0.260          14.02          4.676         316.06          0.207         307.08          0.213          46.28          1.416          13.51          4.850           4.81         13.637
    262144        1108.56          0.236        1087.40          0.241          64.87          4.041        1339.69          0.196        1280.18          0.205         189.09          1.386          57.61          4.550          28.51          9.194
   1048576        4520.63          0.232        4281.06          0.245         274.71          3.817        5222.17          0.201        5018.10          0.209         744.73          1.408         261.15          4.015         256.24          4.092
   4194304       18622.08          0.225       17689.50          0.237        1130.90          3.709       21278.18          0.197       20447.07          0.205        3094.21          1.356        1085.37          3.864         990.69          4.234
  16777216       74625.58          0.225       71043.94          0.236        4410.14          3.804       84582.58          0.198       81079.10          0.207       11928.87          1.406        4457.96          3.763        4106.39          4.086
  67108864      298308.28          0.225      284414.43          0.236       46173.00          1.453      344638.10          0.195      327491.46          0.205       62718.76          1.070       47123.67          1.424       21919.37          3.062
general formula verified
mixed palette verified
grey palette verified
swing palette verified
example avx2 colours verified
memcpy verified
```
