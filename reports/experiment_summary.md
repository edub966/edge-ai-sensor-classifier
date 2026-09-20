# Experiment summary

- **Problem:** classify six daily activities from fixed inertial windows with a compact deployable model.
- **Data:** UCI Human Activity Recognition Using Smartphones, CC BY 4.0, 30 subjects. Six 128-sample channels per window: total acceleration x/y/z and body gyro x/y/z. UCI filtered and segmented these at 50 Hz with 50% window overlap.
- **Split:** fitting 5,729 windows/16 subjects; validation 1,623/5 subjects; original held-out test 2,947/9 subjects. No subject crosses a split.
- **Features:** mean and population standard deviation for each of six channels. Standardization uses fitting data only.
- **Baseline:** majority LAYING, 18.22% on test.
- **Model:** six-class softmax linear classifier, 12 inputs, 78 parameters, deterministic SGD; 77.37% test accuracy.
- **Quantization:** symmetric int8 inputs and weights, int32 biases/accumulation, per-output weight scales, float score comparison; 77.30% test accuracy, 98.00% prediction agreement with float.
- **Embedded design:** generated C++ constants, no heap, prerecorded quantized vectors. Host C++ compiled and matched Python on 24 vectors. ESP32 sketch was written but neither compiled nor executed on a board.
- **Limitations:** no live acquisition or target performance data. Already-filtered UCI windows, overlap, one phone placement, and simple order-free features limit generalization. Walking variants and sitting/standing account for substantial confusion.
- **Next step:** build on a specific ESP32 board, measure firmware flash/RAM and replay latency, then port window feature extraction and test live sensor data.

Exact confusion matrices and measurements are in `artifacts/metrics.json` and `reports/benchmark.md`.
