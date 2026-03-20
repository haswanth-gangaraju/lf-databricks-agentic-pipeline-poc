.PHONY: test lint install clean

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --cov=transforms --cov-report=term-missing --cov-fail-under=90

lint:
	python -m py_compile transforms/*.py tests/*.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .coverage htmlcov
