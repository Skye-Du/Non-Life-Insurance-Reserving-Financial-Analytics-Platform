.PHONY: install etl model dashboard test lint all

install:
	pip install --upgrade pip
	pip install --prefer-binary -e ".[dev]"

etl:
	python -m reserving_platform.etl.pipeline

model:
	python -m reserving_platform.modelling.run_models

dashboard:
	streamlit run dashboard/app.py

test:
	pytest

lint:
	ruff check src tests

all: etl model
