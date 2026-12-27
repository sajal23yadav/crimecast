HOME_DIR ?= work
MONTHS ?= 48
START ?= 2023-01
FORCES ?=

.PHONY: help install synth data prepare backtest allocate audit demo serve test lint clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-11s %s\n",$$1,$$2}'

install:  ## install dependencies
	pip install -r requirements.txt

synth:  ## generate the synthetic dataset (no network)
	python -m crimecast --home $(HOME_DIR) synth --months $(MONTHS)

data:  ## download real data from data.police.uk (archives are over 1 GB each)
	python -m crimecast --home $(HOME_DIR) fetch --start $(START) --months 24 --forces "$(FORCES)"

prepare:  ## grid, panel and features
	python -m crimecast --home $(HOME_DIR) prepare

backtest:  ## rolling-origin evaluation against every baseline
	python -m crimecast --home $(HOME_DIR) backtest --min-train 24 --test-months 12

allocate:  ## produce a patrol plan for the latest month
	python -m crimecast --home $(HOME_DIR) allocate --coverage 0.05

audit:  ## concentration and feedback-loop audit
	python -m crimecast --home $(HOME_DIR) audit

demo: synth prepare backtest allocate audit  ## everything, offline

serve:  ## map + API on http://127.0.0.1:8001
	python -m crimecast --home $(HOME_DIR) serve

test:  ## run the test suite
	python -m pytest tests -q

lint:
	ruff check .

clean:
	rm -rf $(HOME_DIR) .pytest_cache **/__pycache__
