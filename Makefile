.PHONY: install etl model deep close close-ai eval-assistant dashboard test lint all

install:
	pip install --upgrade pip
	pip install --prefer-binary -e ".[dev,ai]"

etl:
	python -m reserving_platform.etl.pipeline

model:
	python -m reserving_platform.modelling.run_models

deep:  # DeepTriangle neural network (needs PyTorch: pip install -e ".[deep]"); takes minutes
	python -m reserving_platform.modelling.deep_triangle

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
