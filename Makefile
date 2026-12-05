run:
	uv run python -m app
mock:
	MOCK_LLM=true uv run python -m app
test:
	uv run pytest -q
