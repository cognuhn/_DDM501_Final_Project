# Document Classification System implementation plan

**Goal:** Deliver a reproducible CPU baseline and BERT training path with hierarchical multi-label routing, a separately evaluated OOD gate and controlled continuous learning.

**Architecture:** Offline data/training/evaluation jobs produce immutable model bundles. A local FastAPI service loads a bundle, routes predictions and records reviewed feedback. Compose adds experiment tracking and monitoring.

**Tech stack:** Python 3.12, scikit-learn, FastAPI, SQLite, MLflow, Prometheus/Grafana; optional PyTorch/Transformers on Kaggle GPU.

**Spec:** docs/SPEC.md

## Global constraints

- Use the exact Kaggle nltkdata/reuters archive and only one canonical copy.
- Keep all 90 topic labels and official test IDs. Multi-label sigmoid, not softmax/top-1.
- No final-test feedback; preserve labels as sets and group duplicate text in fit/validation.
- Derived hierarchy must be labeled as project-defined; no invented official taxonomy.
- No invented scores, executed GPU jobs, CI results or production deployment.
- All project files live inside this new output directory; sources/ is read-only.

## Review focus

- Nested copies and repeated label tokens must not double the data or cardinality.
- Singleton labels must remain in fit while duplicates cannot cross fit/validation.
- Unknown and mixed-label documents must not leak into known-class training in OOD experiments.
- Low confidence and suspected OOD must produce review decisions, not forced routing.
- Test-document feedback, unsafe input and missing model bundles must fail explicitly.

## Task 1 Integrated runnable system

Files: src/reuters_system/{data,metrics,taxonomy,model,train,bert,ood,feedback,api}.py as needed; tests/; requirements*.txt; pyproject.toml; Dockerfile; docker-compose.yml; monitoring/; .github/workflows/; notebooks/Reuters_BERT_Kaggle.ipynb.

Interfaces: CLI data preparation, baseline/BERT training, evaluation, held-out-label OOD evaluation, feedback export/retrain/gate. Public CLI contracts are written to CLI.md by implementer before the parent runs experiments. API uses /v1/classify, /v1/feedback, /health, /ready and /metrics. MLflow is optional at import/test time and enabled in experiment commands.

- [x] Write behavioral tests for data, model, API and workflow behavior.
- [x] Implement archive parsing, robust split, taxonomy and metrics; focused tests pass.
- [x] Implement model bundles, baseline and BERT training/inference; BERT-tiny official test is measured.
- [x] Implement OOD gate and held-out-topic evaluation; measured results are documented.
- [x] Implement reviewed-feedback export/retraining and promotion/rollback gates; test evidence is documented.
- [x] Implement API, monitoring configuration and CI/build/manual deployment paths. Remote CI and Docker execution remain environment-dependent.
- [x] Provide Colab/Kaggle notebooks, exact CLI.md and a local browser demo; 36 tests, 81% coverage and local smoke are documented.

## Task 2 Evidence and analysis

Files: PHAN_TICH_TOPIC_9.md, docs/LITERATURE.md, README.md, ARCHITECTURE.md, CONTRIBUTING.md, docs/{DATA_CARD,MODEL_CARD,OPERATIONS,SUBMISSION_CHECKLIST}.md, reports/.

- [x] Write a critical research shortlist with primary links and scope limitations; full-text reading of every listed paper is outside the MVP.
- [x] Run CPU baseline experiments after validation choices were fixed; retain official benchmark plus decontamination sensitivity.
- [x] Run OOD and feedback workflow checks feasible locally; mark unrun GPU/Docker/remote work.
- [x] Report actual results, limitations and submission checklist. A rubric mapping still needs the instructor's exact scoring sheet.

## Task 3 Review and package

- [x] Run the complete test suite, coverage, notebook/JSON/YAML validation, smoke inference and measured CPU timing.
- [x] Independent read-only review against implementation and SPEC.md found no critical/important findings; full browser interaction and Docker/package build remain unverified.
- [x] Produce a ZIP excluding virtual environments, caches, raw Reuters corpus, credentials and scratch work.
- [x] Deliver the readable analysis plus project package, with clear GPU/Docker/remote-CI limitations.
