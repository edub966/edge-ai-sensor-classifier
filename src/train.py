"""Train a compact six-class softmax linear classifier with deterministic SGD."""
import json
import math
import random
from pathlib import Path
from src.preprocess import PROCESSED, FEATURES, CLASSES

ART = Path('artifacts')
SEED = 42
EPOCHS = 80
LR = 0.025
L2 = 0.0002


def standardize(x, means, stds):
    return [(v - means[j]) / stds[j] for j, v in enumerate(x)]


def predict(x, weights, biases):
    scores = [sum(a * b for a, b in zip(row, x)) + biases[k] for k, row in enumerate(weights)]
    return max(range(len(scores)), key=lambda k: scores[k])


def accuracy(xs, ys, weights, biases):
    return sum(predict(x, weights, biases) == y for x, y in zip(xs, ys)) / len(ys)


def main():
    data = json.loads(PROCESSED.read_text())
    fit = data['fit']
    n = len(fit['x'])
    means = [sum(row[j] for row in fit['x']) / n for j in range(12)]
    stds = [max(math.sqrt(sum((row[j]-means[j])**2 for row in fit['x']) / n), 1e-8) for j in range(12)]
    xs = [standardize(row, means, stds) for row in fit['x']]
    vx = [standardize(row, means, stds) for row in data['validation']['x']]
    weights = [[0.0] * 12 for _ in range(6)]
    biases = [0.0] * 6
    rng = random.Random(SEED)
    indices = list(range(n))
    history = []
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        rate = LR / (1 + epoch / 30)
        for i in indices:
            x, y = xs[i], fit['y'][i]
            scores = [sum(a*b for a,b in zip(row,x)) + biases[k] for k,row in enumerate(weights)]
            maximum = max(scores)
            exp = [math.exp(v-maximum) for v in scores]
            total = sum(exp)
            for k in range(6):
                error = exp[k] / total - (k == y)
                for j in range(12):
                    weights[k][j] -= rate * (error*x[j] + L2*weights[k][j])
                biases[k] -= rate * error
        history.append(accuracy(vx, data['validation']['y'], weights, biases))
    ART.mkdir(exist_ok=True)
    (ART/'preprocessing.json').write_text(json.dumps({'means':means,'stds':stds,'features':FEATURES,'fit_count':n}, indent=2)+'\n')
    (ART/'float_model.json').write_text(json.dumps({'weights':weights,'biases':biases,'classes':CLASSES,
        'training':{'seed':SEED,'epochs':EPOCHS,'learning_rate':LR,'l2':L2,'validation_accuracy_by_epoch':history}}, indent=2)+'\n')
    print(f'Fit {n}, validation {len(vx)}, final validation accuracy {history[-1]:.4f}')


if __name__ == '__main__':
    main()
