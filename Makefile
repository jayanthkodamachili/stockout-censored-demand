.PHONY: help hygiene lint test experiments receipts evidence verify docker-build docker-verify clean

PYTHON ?= python3
PYTHONPATH := src

help:
	@echo "Targets:"
	@echo "  hygiene      Run repo hygiene checks (em dashes, trailers, YAML, badges)"
	@echo "  lint         Run static lint and style checks"
	@echo "  test         Run test suite with JUnit XML and line coverage report"
	@echo "  experiments  Run all deterministic offline experiments to docs/experiments/"
	@echo "  receipts     Collect metrics and verify every published number against prose"
	@echo "  evidence     Regenerate SVG banner, architecture diagram, social card, and HTML explorer"
	@echo "  verify       Run full offline verification (hygiene + lint + test + receipts)"

hygiene:
	$(PYTHON) tools/check_repo_hygiene.py

lint:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/check_lint.py

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/run_tests.py

experiments:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) experiments/run_all.py

receipts:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/collect_metrics.py --skip-tests
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/check_numbers.py

evidence:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/render_diagrams.py
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/build_explorer.py

verify: hygiene lint test receipts

docker-build:
	docker build -t stockout-censored-demand:latest .

docker-verify: docker-build
	docker run --rm stockout-censored-demand:latest verify

clean:
	rm -rf .pytest_cache .ruff_cache coverage.json coverage.xml junit.xml build dist src/*.egg-info
	find . -name "__pycache__" -type d -exec rm -rf {} +
