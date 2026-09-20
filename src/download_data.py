"""Fetch the original UCI HAR inertial-window archive."""
import urllib.request
import zipfile
from pathlib import Path

URL = 'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip'
RAW = Path('data/raw/uci_har_inner.zip')


def main():
    if RAW.exists() and zipfile.is_zipfile(RAW):
        print(f'Using {RAW}')
        return
    RAW.parent.mkdir(parents=True, exist_ok=True)
    outer = RAW.with_name('uci_har_outer.zip')
    urllib.request.urlretrieve(URL, outer)
    with zipfile.ZipFile(outer) as archive:
        RAW.write_bytes(archive.read('UCI HAR Dataset.zip'))
    outer.unlink()
    print(f'Downloaded {RAW}')


if __name__ == '__main__':
    main()
