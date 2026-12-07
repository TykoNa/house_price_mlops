# lint
lint:
	ruff check .
fix-lint: 
	ruff check --fix .

# test
tests: 
	uv run pytest -v tests/

# run 
run-server: 
	uvicorn api.main:app --reload --port 8000