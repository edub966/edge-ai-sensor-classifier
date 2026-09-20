"""Four-category benchmark; device values remain unmeasured until executed."""
import json
import subprocess
import tempfile
import time
from pathlib import Path
from src.preprocess import PROCESSED
from src.train import ART, predict, standardize
from src.quantize import predict_int, quantize_input


def main():
    m=json.loads((ART/'metrics.json').read_text())
    q=json.loads((ART/'quantized_model.json').read_text())
    model=json.loads((ART/'float_model.json').read_text())
    pre=json.loads((ART/'preprocessing.json').read_text())
    data=json.loads(PROCESSED.read_text())
    xs=[standardize(x,pre['means'],pre['stds']) for x in data['test']['x']]
    qxs=[quantize_input(x,q['input_scale']) for x in xs]
    start=time.perf_counter_ns()
    for _ in range(10):
        for x in xs: predict(x,model['weights'],model['biases'])
    float_ns=(time.perf_counter_ns()-start)/(10*len(xs))
    start=time.perf_counter_ns()
    for _ in range(10):
        for x in qxs: predict_int(x,q)
    quant_ns=(time.perf_counter_ns()-start)/(10*len(xs))
    with tempfile.TemporaryDirectory() as directory:
        binary=Path(directory)/'bench'
        subprocess.run(['c++','-std=c++17','-O2','embedded/inference.cpp','embedded/host_benchmark.cpp','-o',str(binary)],check=True)
        cpp_ns=float(subprocess.check_output([str(binary)],text=True).split()[0])
    size={'parameters':78,'float_parameter_bytes':312,'quantized_core_parameter_bytes':96,
          'quantized_scales_bytes':28,'quantized_total_model_bytes':124,
          'float_json_bytes':(ART/'float_model.json').stat().st_size,
          'quantized_json_bytes':(ART/'quantized_model.json').stat().st_size}
    bench={'accuracy':{'population':m['population'],'test_windows':m['counts']['test'],
            'float':m['float_accuracy'],'quantized':m['quantized_accuracy'],'majority':m['baseline_accuracy'],
            'delta_quant_minus_float':m['quantized_accuracy']-m['float_accuracy'],
            'agreement':m['prediction_agreement']},
           'model_size':size,
           'ram_flash':{'model_parameter_storage_bytes':124,'temporary_inference_buffer_bytes':0,
               'host_stack_register_storage':'compiler dependent, unmeasured',
               'esp32_firmware_flash':'UNMEASURED','esp32_firmware_ram':'UNMEASURED'},
           'latency':{'python_float_ns_per_window':float_ns,'python_quantized_ns_per_window':quant_ns,
               'cpp_host_ns_per_window':cpp_ns,'esp32_us_per_window':'UNMEASURED',
               'method':'Python: perf_counter_ns over 10 full test passes; C++: steady_clock, -O2, 100000 x 24 vectors; inference only; macOS arm64 host'}}
    (ART/'benchmark.json').write_text(json.dumps(bench,indent=2)+'\n')
    Path('reports/benchmark.md').write_text('''# Benchmark

All accuracy figures use the original UCI HAR subject-disjoint test set (%d windows). Host timing is measured on this macOS arm64 machine, and varies by load. The C++ timing uses the 24 exported windows.

## 1. Accuracy

| Majority baseline | Float | Quantized | Quantized minus float | Prediction agreement |
|---:|---:|---:|---:|---:|
| %.3f | %.3f | %.3f | %+.3f | %.3f |

See `artifacts/metrics.json` for both 6x6 confusion matrices, with rows actual and columns predicted; `confusion_matrix.png` shows the quantized matrix intensity.

## 2. Model size

78 learned parameters (72 weights and 6 biases). Float32 parameter equivalent: 312 bytes. Quantized: 72 int8 weights + 6 int32 biases = 96 bytes; 7 float32 scales add 28 bytes, totaling 124 model bytes. Float JSON artifact: %d bytes; quantized JSON artifact: %d bytes. JSON includes metadata and is not deployed firmware size.

## 3. RAM / flash

Model constants: 124 bytes logical storage, compiled placement depends on target build. Temporary inference buffer: zero bytes beyond the caller-provided 12-byte input; scalar accumulators/register/stack are compiler dependent. Total ESP32 firmware flash and RAM: **UNMEASURED**. No ESP32 build or hardware was available.

## 4. Latency

Python float: %.1f ns/window; Python quantized: %.1f ns/window (10 full test passes, `perf_counter_ns`). C++ host: %.1f ns/window (100,000 repeats of 24 vectors, `steady_clock`, `-O2`). These are host replay inference times excluding preprocessing and I/O. ESP32 inference: **UNMEASURED**.
'''%(m['counts']['test'],m['baseline_accuracy'],m['float_accuracy'],m['quantized_accuracy'],m['quantized_accuracy']-m['float_accuracy'],m['prediction_agreement'],size['float_json_bytes'],size['quantized_json_bytes'],float_ns,quant_ns,cpp_ns))
    with Path('reports/benchmark.md').open('a') as report:
        report.write('\n### Recall by class\n\n| Class | Float | Quantized |\n|---|---:|---:|\n')
        for name in m['class_names']:
            report.write(f"| {name} | {m['float_recall_by_class'][name]:.3f} | {m['quantized_recall_by_class'][name]:.3f} |\n")
    print('Benchmark written:',bench['accuracy'], 'C++ host ns/window',cpp_ns)


if __name__=='__main__': main()
