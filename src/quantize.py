"""Symmetric int8 features/weights and int32 biases; ties round away from zero."""
import json
import math
from pathlib import Path
from src.train import ART, standardize
from src.preprocess import PROCESSED


def round_away(value):
    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def clamp_int8(value):
    return max(-127, min(127, value))


def quantize_value(value, scale):
    if scale <= 0:
        raise ValueError('Scale must be positive')
    return clamp_int8(round_away(value / scale))


def quantize_input(x, scale):
    return [quantize_value(v, scale) for v in x]


def predict_int(x, model):
    scores = [sum(a*b for a,b in zip(row,x)) + model['biases'][k]
              for k,row in enumerate(model['weights'])]
    # Class-dependent scales require rescaling before argmax. Float only at this final step.
    return max(range(6), key=lambda k: scores[k] * model['input_scale'] * model['weight_scales'][k])


def main():
    data = json.loads(PROCESSED.read_text())
    pre = json.loads((ART/'preprocessing.json').read_text())
    model = json.loads((ART/'float_model.json').read_text())
    fit_x = [standardize(x,pre['means'],pre['stds']) for x in data['fit']['x']]
    input_scale = max(abs(v) for row in fit_x for v in row) / 127
    weight_scales = [max(abs(v) for v in row) / 127 for row in model['weights']]
    weights = [[quantize_value(v,weight_scales[k]) for v in row] for k,row in enumerate(model['weights'])]
    biases = [round_away(v/(input_scale*weight_scales[k])) for k,v in enumerate(model['biases'])]
    q = {'input_scale':input_scale,'weight_scales':weight_scales,'weights':weights,'biases':biases,
         'input_zero_point':0,'weight_zero_points':[0]*6,'rounding':'nearest, ties away from zero',
         'clamp':[-127,127],'accumulator':'int32'}
    (ART/'quantized_model.json').write_text(json.dumps(q,indent=2)+'\n')
    def floats(values): return ', '.join(f'{v:.17g}f' for v in values)
    def ints(values): return ', '.join(str(v) for v in values)
    header = '''#pragma once
#include <stdint.h>
namespace edge_model {
constexpr int INPUTS = 12;
constexpr int CLASSES = 6;
constexpr float INPUT_SCALE = %s;
constexpr float WEIGHT_SCALES[6] = {%s};
constexpr int8_t WEIGHTS[6][12] = {
%s
};
constexpr int32_t BIASES[6] = {%s};
}
''' % (f'{input_scale:.17g}f',floats(weight_scales),',\n'.join('  {'+ints(row)+'}' for row in weights),ints(biases))
    Path('embedded/model_quantized.h').write_text(header)
    test_x = [quantize_input(standardize(x,pre['means'],pre['stds']),input_scale) for x in data['test']['x']]
    selected = list(range(0,len(test_x),max(1,len(test_x)//24)))[:24]
    labels = [data['test']['y'][i] for i in selected]
    vector_header = '''#pragma once
#include <stdint.h>
namespace edge_vectors {
constexpr int COUNT = %d;
constexpr int8_t X[COUNT][12] = {
%s
};
constexpr uint8_t EXPECTED[COUNT] = {%s};
constexpr uint16_t ORIGINAL_INDEX[COUNT] = {%s};
}
''' % (len(selected), ',\n'.join('  {'+ints(test_x[i])+'}' for i in selected),ints(labels),ints(selected))
    Path('embedded/test_vectors.h').write_text(vector_header)
    print('Input scale',input_scale,'quantized model written')


if __name__ == '__main__':
    main()
