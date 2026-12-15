# Edge AI Sensor Classifier

A reproducible six-class activity classifier using prerecorded inertial windows from [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones) (CC BY 4.0). The project compares a majority baseline, a compact floating-point linear model, and integer-quantized inference. The C++ implementation and Arduino sketch replay held-out windows; no live sensor data or ESP32 execution is claimed.

**At a glance** (held-out test subjects, 2,947 windows; host results)

| | Accuracy | Parameter storage |
|---|---:|---:|
| Majority baseline | 18.22% | — |
| Float linear model | 77.37% | 312 bytes |
| int8 quantized model | 77.30% | 124 bytes incl. scales |

`make verify` fails if host C++ predictions disagree with Python on the exported vectors. ESP32 execution, device latency, firmware flash and RAM are not yet measured. Details in [Results](#results).

## Data and pipeline

The source contains waist-mounted smartphone accelerometer and gyroscope recordings from 30 subjects. UCI supplies filtered 128-sample windows at 50 Hz with 50% overlap. We use three axes of **total acceleration** and three axes of **body angular velocity**. For each axis, compute arithmetic mean and population standard deviation, giving 12 features. Total acceleration retains posture/gravity cues; gyro variability describes motion. We do not use UCI's 561 engineered features.

The original subject-disjoint test split stays held out (2,947 windows). Five subjects from UCI's training split form validation (1,623 windows); the other 16 form fitting (5,729 windows). Feature means and standard deviations for standardization are fit only on fitting windows. No selection or calibration uses test windows. All six classes are WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, and LAYING.

`src/train.py` fits a six-output softmax linear classifier with seeded stochastic gradient descent (80 epochs, initial learning rate 0.025 with decay, L2=0.0002). There are 72 weights and 6 biases. Validation accuracy at the final epoch is 85.95%; the selected configuration is fixed in code. The baseline always predicts the most frequent fitting class, LAYING.

## Quantization and embedded path

Standardized features use one symmetric int8 scale, computed from the maximum absolute fitting feature: `s_x = 0.06381189225461296`. Each output row uses its own symmetric int8 weight scale. Zero points are zero. Values round to nearest with ties away from zero and clamp to [-127, 127]. Biases round into int32 using `s_x × s_w[k]`; dot products and bias addition use int32. Each class accumulator is multiplied by its weight scale for argmax; the common input scale cancels. Thus C++ scoring still uses one float multiply per class. In the sketch, input vectors are already standardized and quantized. Raw-window feature extraction and standardization have not been ported to the ESP32.

`embedded/inference.cpp` runs inference without Python. `embedded/test_vectors.h` contains 24 exported windows from the held-out test split. `embedded/esp32_inference/esp32_inference.ino` replays them locally, prints expected and predicted labels, and times inference separately from Serial output. No compatible ESP32 board, Arduino CLI, PlatformIO, or ESP-IDF was detected; the sketch was not cross-compiled or run.

## Results

| Test metric (2,947 windows) | Value |
|---|---:|
| Majority baseline | 18.22% |
| Float linear model | 77.37% |
| Quantized model | 77.30% |
| Quantized minus float | -0.07 percentage points |
| Float/quantized prediction agreement | 98.00% |

The quantized model changes 59 of 2,947 predictions. Walking upstairs is often classified as walking (173 of 471); sitting and standing are also confused. See [benchmark report](reports/benchmark.md), [metrics](artifacts/metrics.json), and [confusion chart](reports/confusion_matrix.png) for exact results and matrices.

Float32 learned parameters occupy 312 bytes. The quantized representation has 96 bytes of int8 weights/int32 biases plus 28 bytes of scales, or 124 bytes total. These are logical parameter bytes, not a firmware size. JSON artifacts are larger because they include text and metadata. Python and C++ host inference timing is in the benchmark report. ESP32 latency, firmware flash, and RAM are **UNMEASURED**.

## Reproduce

Requires Python 3.11+ and a C++17 compiler. Python uses the standard library only. Network is required on the first `make data` run. Downloaded and derived data are gitignored.

```sh
make verify
```

Or run stages separately: `make data`, `make train`, `make test`, `make benchmark`. `make setup` installs the empty Python dependency list. The complete pipeline regenerates artifacts and fails if C++ predictions disagree with Python on the exported vectors.

## Limits

UCI's windows are already filtered and overlap within a subject. The test is a different-subject evaluation from the same study, not evidence of performance on other phones, sensor placements, free-living settings, or live ESP32 sensing. The compact statistics discard time ordering, contributing to confusion among walking variants. Host timing excludes raw-window preprocessing and does not predict ESP32 speed or energy. Firmware storage and stack usage require a real target build. The validation split and training configuration are fixed; this is a demonstration, not an extensive model search.
