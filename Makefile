.PHONY: install etl model close close-ai eval-assistant dashboard test lint all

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

eval-assistant:
	python -m reserving_platform.assistant.evaluate

dashboard:
	streamlit run dashboard/app.py

test:
	pytest

lint:
	ruff check src tests dashboard

all: etl model close
