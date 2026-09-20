"""Deterministic features from six 128-sample inertial channels."""
import json
import math
import zipfile
from pathlib import Path

CHANNELS = [f'{sensor}_{axis}' for sensor in ('total_acc', 'body_gyro') for axis in 'xyz']
FEATURES = [f'{channel}_{stat}' for channel in CHANNELS for stat in ('mean', 'std')]
CLASSES = ['WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', 'SITTING', 'STANDING', 'LAYING']
ZIP = Path('data/raw/uci_har_inner.zip')
PROCESSED = Path('data/processed/features.json')


def channel_features(samples):
    if len(samples) != 128:
        raise ValueError('Expected a 128-sample window')
    mean = sum(samples) / 128
    std = math.sqrt(sum((v - mean) ** 2 for v in samples) / 128)
    return [mean, std]


def read_split(archive, split):
    prefix = f'UCI HAR Dataset/{split}/'
    labels = [int(v) - 1 for v in archive.read(prefix + f'y_{split}.txt').decode().split()]
    subjects = [int(v) for v in archive.read(prefix + f'subject_{split}.txt').decode().split()]
    features = [[] for _ in labels]
    for channel in CHANNELS:
        name = prefix + f'Inertial Signals/{channel}_{split}.txt'
        rows = archive.read(name).decode().splitlines()
        if len(rows) != len(labels):
            raise ValueError(f'Row mismatch: {name}')
        for index, row in enumerate(rows):
            features[index].extend(channel_features([float(v) for v in row.split()]))
    return {'x': features, 'y': labels, 'subjects': subjects}


def main():
    if not ZIP.exists():
        raise SystemExit('Run make data first')
    with zipfile.ZipFile(ZIP) as archive:
        train = read_split(archive, 'train')
        test = read_split(archive, 'test')
    # Fixed subjects from the original training population; test subjects remain untouched.
    validation_subjects = [1, 3, 5, 6, 7]
    fit = {'x': [], 'y': [], 'subjects': []}
    validation = {'x': [], 'y': [], 'subjects': []}
    for x, y, subject in zip(train['x'], train['y'], train['subjects']):
        target = validation if subject in validation_subjects else fit
        target['x'].append(x)
        target['y'].append(y)
        target['subjects'].append(subject)
    data = {'fit': fit, 'validation': validation, 'test': test,
            'validation_subjects': validation_subjects, 'features': FEATURES, 'classes': CLASSES}
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED.write_text(json.dumps(data, separators=(',', ':')))
    print('Extracted', {key: len(data[key]['y']) for key in ('fit', 'validation', 'test')})


if __name__ == '__main__':
    main()
