.PHONY: install etl model close close-ai dashboard test lint all

install:
	pip install --upgrade pip
	pip install --prefer-binary -e ".[dev,ai]"

etl:
	python -m reserving_platform.etl.pipeline

model:
	python -m reserving_platform.modelling.run_models

close:
	python -m reserving_platform.close.run_close

close-ai:
	python -m reserving_platform.close.run_close --commentary

dashboard:
	streamlit run dashboard/app.py

test:
	pytest

lint:
	ruff check src tests

all: etl model close
