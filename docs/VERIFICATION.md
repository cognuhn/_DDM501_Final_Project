# Verification status

Verified locally on Windows 11, Python 3.12.14, 2026-11-19.

## Passed

- Full pytest suite: 36 tests passed, including the web demo route; 30 subtests passed.
- Coverage: 81% overall; report at `reports/coverage.json`.
- Ruff: `ruff check src tests` passed.
- Notebook JSON and code-cell syntax: all four notebooks parsed.
- Docker Compose, Prometheus, Alertmanager and Grafana JSON/YAML files parsed.
- API smoke with `artifacts/baseline-v1`: `/health` and `/ready` returned 200; `/v1/classify` routed “crude” to `queue.energy`.
- API serves the local browser demo at `/`; UI assets are included as package data.
- Browser JavaScript passes `node --check`; an independent read-only review found no critical/important UI/API issues.
- Baseline official-test report exists at `reports/baseline_test.json`.
- BERT-tiny official-test evaluation ran once on 2026-11-19; report at `reports/bert_tiny_v2_test.json`.
- Colab split implementation matched the repository split IDs: 6,215 fit, 1,554 validation, 90 labels, no normalized-text overlap.

## Environment limits

- The Python environment contains CPU-only PyTorch. The host lists a GTX 1650, but `torch.cuda.is_available()` is false. BERT-tiny was trained on CPU; the BERT-base Colab notebook has not been run here.
- Docker CLI/Engine is not installed, so image build and Compose health checks were not run.
- This project folder has no Git metadata or remote. GitHub Actions and remote deployment were not run.
- Wheel creation failed on this Windows path with `WinError 206` while copying egg-info. Isolated build also could not download `wheel` because network access is unavailable. The source Colab bundle is created separately and checked to exclude data and model artifacts.
- The page route and its static HTML were verified, but a browser-driven classify/feedback interaction and packaged wheel installation were not exercised.

## Warnings

- FastAPI's `TestClient` emits a Starlette deprecation warning for the installed `httpx` integration; tests still pass.
- Coverage uses its Python tracer because the C tracer is blocked by the host's application-control policy.

Results describe this environment only. They do not prove remote CI, Docker, or Colab execution.
