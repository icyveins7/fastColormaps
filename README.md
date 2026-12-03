# fastColormaps

## Run the sweep

Release is the default. GCC and Clang build `lut_baseline` with `-O3 -march=native`. MSVC uses `/O2` and, on x86, `/arch:AVX2`. Fast-math is not enabled.

```bash
cmake -S . -B build
cmake --build build
./build/lut_baseline
```

With no argument, the benchmark times lookup, direct colour calculation, and memcpy from 4,096 to 67,108,864 pixels. `./build/lut_baseline <number_of_pixels>` times one size.

## Measurements

This run is the sweep printed while building this branch in the cloud environment, on 3 December 2026, with GCC 13.3 and the Release flags above. It is not a result from Gabriel's PC.

Times are average microseconds per call. Throughput is gigapixels per second. Each pixel reads 4 input bytes and writes 4 output bytes (`Gpix/s * 8 = GB/s`). Direct colours matched the LUT, and memcpy matched the source, at every size.

```
Average time per call (us) and throughput (Gpix/s).
Each pixel reads 4 input bytes and writes 4 output bytes (Gpix/s * 8 = GB/s).
    pixels         lut_us     lut_Gpix/s      direct_us  direct_Gpix/s      memcpy_us  memcpy_Gpix/s
      4096           3.52          1.164           3.37          1.217           0.07         60.922
     16384          53.56          0.306          44.49          0.368           1.21         13.486
     65536         241.85          0.271         238.57          0.275           4.81         13.625
    262144        1020.37          0.257        1045.90          0.251          30.48          8.601
   1048576        4146.48          0.253        4273.29          0.245         247.25          4.241
   4194304       16823.11          0.249       17063.62          0.246         986.08          4.253
  16777216       68494.74          0.245       70271.21          0.239        3961.21          4.235
  67108864      275769.23          0.243      284671.49          0.236       21793.95          3.079
direct colours verified
memcpy verified
```
