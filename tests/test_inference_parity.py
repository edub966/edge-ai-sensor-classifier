import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from src.quantize import predict_int, quantize_input
from src.train import standardize

class TestParity(unittest.TestCase):
    def test_compiled_cpp_vectors(self):
        q=json.loads(Path('artifacts/quantized_model.json').read_text())
        pre=json.loads(Path('artifacts/preprocessing.json').read_text())
        data=json.loads(Path('data/processed/features.json').read_text())
        selected=list(range(0,len(data['test']['x']),max(1,len(data['test']['x'])//24)))[:24]
        expected=[predict_int(quantize_input(standardize(data['test']['x'][i],pre['means'],pre['stds']),q['input_scale']),q) for i in selected]
        with tempfile.TemporaryDirectory() as directory:
            binary=Path(directory)/'parity'
            subprocess.run(['c++','-std=c++17','-O2','embedded/inference.cpp','embedded/host_parity.cpp','-o',str(binary)],check=True)
            actual=[int(v) for v in subprocess.check_output([str(binary)],text=True).split()]
        self.assertEqual(actual,expected)
