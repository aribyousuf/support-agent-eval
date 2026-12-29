.PHONY: install lint test demo ci ci-live redteam review clean

install:
	pip install -e ".[dev,openai]"

lint:
	ruff check src tests
	ruff format --check src tests
	mypy

test:
	pytest --cov=supportevals --cov-report=term-missing:skip-covered

demo:            ## full lifecycle offline -> reports/report.html
	sevals demo

ci:              ## golden set vs committed baseline (offline, every PR)
	sevals ci --mode regression

ci-live:         ## golden set vs absolute thresholds on the pinned live model
	SEVALS_PROVIDER=openai sevals ci --mode absolute

redteam:
	sevals redteam

review:          ## hotkey review UI for the monitoring queue
	sevals review

clean:
	rm -rf runs reports .cache .pytest_cache .mypy_cache .ruff_cache
