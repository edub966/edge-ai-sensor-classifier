PYTHON ?= python3
.PHONY: setup data train test benchmark verify
setup:
	$(PYTHON) -m pip install -r requirements.txt
data:
	$(PYTHON) -m src.download_data
	$(PYTHON) -m src.preprocess
train: data
	$(PYTHON) -m src.train
	$(PYTHON) -m src.quantize
test:
	$(PYTHON) -m unittest discover -s tests -v
benchmark:
	$(PYTHON) -m src.evaluate
	$(PYTHON) -m src.benchmark
verify: train test benchmark
