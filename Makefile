# Every target except install runs inside the uv-managed environment of this repo.
# install puts the lightly-b2-select command on your PATH (uv tool install --editable .).
# NONCE: test/demo run id under lightly-b2-active-learning-selection/<nonce>/.
# Defaults to a fresh <UTC time>-<4 hex>. KEEP=1: keep demo objects.
# DEVICE: auto (default), mps, cuda or cpu for training and embedding. ALL=1: verify lists every object.
NONCE ?=
KEEP ?=
DEVICE ?=
ALL ?=

.PHONY: setup install test test-offline demo verify cleanup

setup:
	uv sync --frozen

install:
	uv tool install --editable .

# Offline unit tests plus the integration test against real B2 (needs B2 credentials).
test:
	uv run pytest -q -s $(if $(NONCE),--nonce $(NONCE),) $(if $(DEVICE),--device $(DEVICE),)

# Offline unit tests only (what CI runs; no credentials).
test-offline:
	uv run pytest -m "not b2" -q

demo:
	uv run lightly-b2-select demo $(if $(NONCE),--nonce $(NONCE),) $(if $(KEEP),--keep,) $(if $(DEVICE),--device $(DEVICE),)

verify:
	@test -n "$(NONCE)" || { echo "usage: make verify NONCE=<nonce of a KEEP=1 demo>" >&2; exit 2; }
	uv run lightly-b2-select verify --nonce $(NONCE) $(if $(ALL),--all,)

cleanup:
	@test -n "$(NONCE)" || { echo "usage: make cleanup NONCE=<nonce of a KEEP=1 demo>" >&2; exit 2; }
	uv run lightly-b2-select cleanup --nonce $(NONCE)
