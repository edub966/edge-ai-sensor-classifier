# Embedded inference

`model_quantized.h` contains generated constants. `inference.cpp` accepts 12 **already standardized and quantized** int8 features. It accumulates six int32 dot products, then compares scores after one float multiply per output. It needs no Python or heap allocation. The caller owns the 12-byte input buffer.

`test_vectors.h` exports 24 held-out examples. `esp32_inference/esp32_inference.ino` replays these and times only calls to `edge::predict` using `micros()`. Serial printing happens outside the timed loop. The sketch includes `../inference.cpp` so Arduino also compiles the shared implementation from this repository layout. If copying into a standalone Arduino sketch folder, copy `inference.cpp`, `inference.h`, `model_quantized.h`, and `test_vectors.h` beside the `.ino` and change the two `../` includes to local filenames. The sketch has not been built or run on target hardware in this environment. Raw sensor acquisition and feature extraction are outside this inference-only replay.

Host parity is tested with `make test`. Host timing comes from `embedded/host_benchmark.cpp` compiled with `-O2`, not an ESP32 timing measurement.
