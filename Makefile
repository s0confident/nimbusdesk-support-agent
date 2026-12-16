CONFIG ?= baseline
CONCURRENCY ?= 4
UV = uv --cache-dir /tmp/nimbusdesk-uv-cache

.PHONY: up health seed test lint eval load down clean chat switch gate
up:
	$(UV) run --frozen python -m scripts.manage up --config $(CONFIG)
health:
	$(UV) run --frozen python -m scripts.manage health
seed:
	$(UV) run --frozen python -m scripts.manage seed --config $(CONFIG)
test:
	$(UV) run --frozen --group test pytest -q
lint:
	$(UV) run --frozen --group test ruff check .
	$(UV) run --frozen --group test ruff format --check .
eval:
	$(UV) run --frozen python -m scripts.manage eval --config $(CONFIG)
load:
	$(UV) run --frozen python -m scripts.manage load --config $(CONFIG) --concurrency $(CONCURRENCY)
down:
	$(UV) run --frozen python -m scripts.manage down
clean:
	$(UV) run --frozen python -m scripts.manage clean
chat:
	$(UV) run --frozen python -m scripts.manage chat
switch:
	$(UV) run --frozen python -m scripts.manage switch --config $(CONFIG)
gate: test lint
	$(UV) run --frozen python -m scripts.release
