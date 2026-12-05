.PHONY: install data test lint app evals

install:
	pip install -e ".[dev]"

data:
	plant-insights generate --force

test:
	pytest --cov=plant_insights --cov-report=term-missing

lint:
	ruff check . && ruff format --check .

app:
	streamlit run app.py

evals:
	python evals/run_evals.py
