# HANDOFF (v1, 2026-12-03)
State: code complete, ruff + 9 pytest tests pass, one real training run done locally, API served from registry on port 8011 and answered /health and /predict. Local git repo, nothing pushed.

Not verified: Docker build/run (Docker 29.9.3 installed, daemon not running). Run `./tasks.ps1 docker` once and fix anything before pushing. CI not run (no remote).

CEO TODOs (grep `TODO(CEO)`): README "why" paragraph; MLflow UI screenshots; one extra validation rule or endpoint (src/mlops_serving/api.py); create hosting account and deploy; replace OWNER in CI badge; update README status/clean-clone line.

Decisions: SQLite store (MLflow 3.18 blocks the ./mlruns file store); cloudpickle serialisation (skops untrusted-type error); model mounted into the container, not baked in; HistGradientBoosting to avoid extra dependencies.
