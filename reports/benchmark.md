# Benchmark

All accuracy figures use the original UCI HAR subject-disjoint test set (2947 windows). Host timing is measured on this macOS arm64 machine, and varies by load. The C++ timing uses the 24 exported windows.

## 1. Accuracy

| Majority baseline | Float | Quantized | Quantized minus float | Prediction agreement |
|---:|---:|---:|---:|---:|
| 0.182 | 0.774 | 0.773 | -0.001 | 0.980 |

See `artifacts/metrics.json` for both 6x6 confusion matrices, with rows actual and columns predicted; `confusion_matrix.png` shows the quantized matrix intensity.

## 2. Model size

78 learned parameters (72 weights and 6 biases). Float32 parameter equivalent: 312 bytes. Quantized: 72 int8 weights + 6 int32 biases = 96 bytes; 7 float32 scales add 28 bytes, totaling 124 model bytes. Float JSON artifact: 4522 bytes; quantized JSON artifact: 1325 bytes. JSON includes metadata and is not deployed firmware size.

## 3. RAM / flash

Model constants: 124 bytes logical storage, compiled placement depends on target build. Temporary inference buffer: zero bytes beyond the caller-provided 12-byte input; scalar accumulators/register/stack are compiler dependent. Total ESP32 firmware flash and RAM: **UNMEASURED**. No ESP32 build or hardware was available.

## 4. Latency

Python float: 4620.9 ns/window; Python quantized: 5672.6 ns/window (10 full test passes, `perf_counter_ns`). C++ host: 9.8 ns/window (100,000 repeats of 24 vectors, `steady_clock`, `-O2`). These are host replay inference times excluding preprocessing and I/O. ESP32 inference: **UNMEASURED**.
