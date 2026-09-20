"""Held-out evaluation and a dependency-free PNG confusion chart."""
import json
import math
import struct
import zlib
from collections import Counter
from pathlib import Path
from src.preprocess import PROCESSED, CLASSES
from src.train import ART, predict, standardize
from src.quantize import predict_int, quantize_input


def png_matrix(matrix, path):
    # A small, lossless 6x6 red intensity chart (rows actual, columns predicted).
    scale = 40
    width = height = 6*scale
    max_count = max(max(row) for row in matrix)
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            v = matrix[y//scale][x//scale] / max_count
            raw.extend((255, int(255*(1-v)), int(255*(1-v))))
    def chunk(tag,payload):
        return struct.pack('>I',len(payload))+tag+payload+struct.pack('>I',zlib.crc32(tag+payload))
    result = b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,8,2,0,0,0))
    result += chunk(b'IDAT',zlib.compress(bytes(raw)))+chunk(b'IEND',b'')
    path.write_bytes(result)


def main():
    data = json.loads(PROCESSED.read_text())
    pre = json.loads((ART/'preprocessing.json').read_text())
    model = json.loads((ART/'float_model.json').read_text())
    q = json.loads((ART/'quantized_model.json').read_text())
    test = data['test']
    xs = [standardize(row,pre['means'],pre['stds']) for row in test['x']]
    preds = [predict(x,model['weights'],model['biases']) for x in xs]
    qpreds = [predict_int(quantize_input(x,q['input_scale']),q) for x in xs]
    majority = Counter(data['fit']['y']).most_common(1)[0][0]
    confusion = [[0]*6 for _ in range(6)]
    qconfusion = [[0]*6 for _ in range(6)]
    for actual,p,qp in zip(test['y'],preds,qpreds):
        confusion[actual][p] += 1
        qconfusion[actual][qp] += 1
    n = len(preds)
    metrics = {'dataset':'UCI HAR Using Smartphones, inertial signals','population':'original subject-disjoint test split',
        'counts':{part:len(data[part]['y']) for part in ('fit','validation','test')},
        'subjects':{part:sorted(set(data[part]['subjects'])) for part in ('fit','validation','test')},
        'class_names':CLASSES,'float_accuracy':sum(p==y for p,y in zip(preds,test['y']))/n,
        'quantized_accuracy':sum(p==y for p,y in zip(qpreds,test['y']))/n,
        'majority_class':CLASSES[majority],'baseline_accuracy':test['y'].count(majority)/n,
        'prediction_agreement':sum(p==qp for p,qp in zip(preds,qpreds))/n,
        'float_confusion':confusion,'quantized_confusion':qconfusion,
        'float_recall_by_class':{CLASSES[k]:confusion[k][k]/sum(confusion[k]) for k in range(6)},
        'quantized_recall_by_class':{CLASSES[k]:qconfusion[k][k]/sum(qconfusion[k]) for k in range(6)},
        'quantization_changed_indices':[i for i,(p,qp) in enumerate(zip(preds,qpreds)) if p != qp]}
    (ART/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    Path('reports').mkdir(exist_ok=True)
    png_matrix(qconfusion,Path('reports/confusion_matrix.png'))
    print('Test float',metrics['float_accuracy'],'quantized',metrics['quantized_accuracy'],
          'baseline',metrics['baseline_accuracy'],'agreement',metrics['prediction_agreement'])


if __name__ == '__main__':
    main()
