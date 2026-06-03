.PHONY: install lint typecheck test run docker clean

install:
	pip install -e ".[dev]"

lint:
	ruff check src/ tests/ ; ruff format --check src/ tests/

typecheck:
	mypy --strict src/

test:
	pytest

run:
	python -m agent_eval_mcp

docker:
	docker build -t agent-eval-mcp:latest .

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov dist build *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
