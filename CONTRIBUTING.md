# Contributing

1. `pip install -e ".[dev]"`
2. Before sending changes run `ruff check . && ruff format --check . && mypy src && pytest -q`.
3. New algorithms need a test with analytic or synthetic ground truth and a fixed seed.
