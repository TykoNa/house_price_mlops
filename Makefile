# lint
lint:
	ruff check .
fix-lint:
	ruff check --fix .

# check types
typecheck:
	uv run pyrefly check

# test
tests:
	uv run pytest -v tests/

# run ci
ci: lint tests typecheck

# run
run-server:
	uvicorn api.main:app --reload --port 8000
