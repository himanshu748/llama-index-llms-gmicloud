help:	## Show all Makefile targets.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[33m%-30s\033[0m %s\n", $$1, $$2}'

lint:	## Run ruff linter.
	ruff check .

format:	## Auto-fix lint and format with ruff.
	ruff check --fix .
	ruff format .

test:	## Run unit tests (no live API calls).
	pytest tests

live-test:	## Run live GMI Cloud checks (requires GMI_API_KEY and GMI_LIVE_TEST=1).
	GMI_LIVE_TEST=1 pytest tests -m live
