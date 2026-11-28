PY ?= python

.PHONY: install data train evaluate test serve batch benchmark robustness drift validate all

install:      ## create env deps
	$(PY) -m pip install -r requirements.txt
data:         ## download + checksum-verify dataset, run split + leakage audit
	$(PY) -m src.data_pipeline
train: data   ## fit baselines + LightGBM, tune threshold, export artifacts/
	$(PY) -m src.train
evaluate:     ## score held-out test window, write reports/ + figures
	$(PY) -m src.evaluate && $(PY) -m src.anomaly
test:         ## unit + API tests (no dataset download needed)
	$(PY) -m pytest -q
serve:        ## run REST API on :8000
	$(PY) -m uvicorn serving.app:app --host 0.0.0.0 --port 8000
batch:        ## batch-score the committed unseen sample
	$(PY) -m serving.predict_batch --input data/sample_unseen.csv --output reports/scored_sample.csv --id-col transaction_id
benchmark:    ## latency percentiles + throughput
	$(PY) -m serving.benchmark
robustness:   ## edge-case matrix
	$(PY) -m serving.robustness
drift:        ## drift scenarios (needs dataset)
	$(PY) -m monitoring.simulate_drift
all: train evaluate test benchmark robustness drift
validate:     ## run every step + 74 checks -> reports/VALIDATION_REPORT.md
	$(PY) -m scripts.validate_system
