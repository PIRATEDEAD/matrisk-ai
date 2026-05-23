.PHONY: install test pipeline api dashboard docker

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

pipeline:
	python -m matrisk_ai.cli

api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000

dashboard:
	streamlit run app/streamlit_app.py

docker:
	docker compose up --build

