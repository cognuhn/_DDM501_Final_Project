# Exact CLI contracts

Download the original Reuters archive to `data/raw/reuters.zip` before preparation. Promotion pointers store artifact references relative to the pointer file, so the entire artifacts tree can move from the host to `/app/artifacts` unchanged. The `gate --incumbent` argument accepts either an artifact directory or an active pointer; digests are calculated over the resolved immutable bundle.

Compose initially uses `/app/artifacts/baseline-v1`. After a passing promotion creates `artifacts/active.json`, select the mounted pointer and recreate the API service:

```powershell
$env:REUTERS_ARTIFACT='/app/artifacts/active.json'
docker compose up -d --force-recreate api
# After rollback, use the same target and restart to reload the pointer:
docker compose restart api
```

For local Python execution use `$env:REUTERS_ARTIFACT='artifacts/active.json'` and restart uvicorn. Keep the referenced immutable versions beside the pointer. Gate files remain trusted local audit records bound to the evaluated artifact digests and canonical paths; rerun the gate if moving artifact directories before activation. Activation checks the current resolved incumbent to reject stale gates. Existing absolute pointers are readable on their original host; re-activate to create portable references before moving the tree.

OOD partitioning is performed over complete normalized-text groups before fitting. A group spanning known/proxy/unseen/mixed roles is quarantined into `conflict`, with original IDs and label sets retained. Reports include group/row counts, known-only exclusions, labels lost to quarantine and zero known/held-out content overlap. Conflict rejection is a separate diagnostic; repeated rows within one partition are dependent observations.

Validation gate integrity checks currently bind document IDs and normalized content hashes, but do not cryptographically bind validation label assignments. Preserve prepared data as read-only; accidental edits to validation labels remain a disclosed local-workflow limitation.

Additional fit-only tuning and Responsible AI diagnostics (run before final-test selection; an already reported baseline remains frozen):

```powershell
python -m reuters_system tune --data data/prepared --out reports/fit_only_tuning.json --c-values 0.5 4 16 --repeats 3
python -m reuters_system responsible-ai --artifact artifacts/baseline-v1 --data data/prepared --out reports/responsible_ai.json --limit 100
python -m pip install -r requirements-explain.txt
Invoke-RestMethod http://127.0.0.1:8000/v1/explain -Method Post -ContentType application/json -Body '{"text":"Oil producers cut crude output.","label":"crude","method":"lime"}'
```

`tune` uses nested calibration in repeated duplicate-group holdouts of fit only; it does not claim disjoint k-fold CV. Every label retains a fit positive; evaluation gaps are disclosed. Refit a chosen future candidate using `train --c VALUE` and a new artifact name. Responsible AI reports validation text-length slices, label-frequency slices and case/whitespace perturbations. Protected-group fairness remains unmeasured without demographic labels. LIME is optional and slow, separate from main inference.

Before `docker compose up`, copy `.env.example` to `.env` and set the local Grafana password. Images and remote CI/deployment are provided but must be executed separately; no successful Docker run is claimed by their presence.

Run from this project directory using Python 3.12+. Commands below use PowerShell. CPU install: `python -m pip install -e . -r requirements-dev.txt`; optional tracking: `python -m pip install -r requirements-tracking.txt`. Do not install BERT dependencies for the CPU baseline.

```powershell
$env:PYTHONPATH='src'
python -m reuters_system prepare --archive data/raw/reuters.zip --out data/prepared --validation-fraction 0.2 --seed 42
python -m reuters_system train --data data/prepared --out artifacts/baseline-v1 --version baseline-v1 --max-features 40000 --seed 42 --min-support 5
python -m reuters_system evaluate --artifact artifacts/baseline-v1 --data data/prepared --split test --out reports/baseline_test.json
python -m reuters_system benchmark --artifact artifacts/baseline-v1 --data data/prepared --out reports/baseline_latency.json --repetitions 100
python -m reuters_system ood-evaluate --data data/prepared --proxy-topics coffee cocoa --unseen-topics ship rubber --out reports/ood_simulation.json
$env:REUTERS_ARTIFACT='artifacts/baseline-v1'
$env:REUTERS_DB='data/events.sqlite3'
python -m uvicorn reuters_system.api:app --host 127.0.0.1 --port 8000
```

All data/artifact output directories must be new. Thresholding is fit on validation only. Training writes `training_report.json` with fixed/global/support-aware comparisons; evaluation reports all official test identities plus duplicate sensitivity. OOD simulation uses official training only, holding complete mixed documents out of known fitting; proxy and unseen topics are disjoint. The .05 ID rejection budget fixes the heuristic centroid gate; proxy labels provide development diagnostics, not a claim about external domains.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/v1/classify -Method Post -ContentType application/json -Body '{"text":"Oil producers announced a crude petroleum output cut.","document_id":"demo-1"}'
Invoke-RestMethod http://127.0.0.1:8000/v1/feedback -Method Post -ContentType application/json -Body '{"text":"Oil producers announced a crude petroleum output cut.","document_id":"demo-1","decision":"confirmed","labels":["crude"],"reviewer":"instructor"}'
python -m reuters_system feedback-export --db data/events.sqlite3 --artifact artifacts/baseline-v1 --out data/reviewed.jsonl
python -m reuters_system train --data data/prepared --feedback data/reviewed.jsonl --out artifacts/baseline-v2 --version baseline-v2
python -m reuters_system gate --incumbent artifacts/baseline-v1 --candidate artifacts/baseline-v2 --data data/prepared --out reports/gate_v2.json --micro-tolerance 0.005
python -m reuters_system activate --candidate artifacts/baseline-v2 --gate reports/gate_v2.json --pointer artifacts/active.json
# Restart API with REUTERS_ARTIFACT=artifacts/active.json after activation.
python -m reuters_system rollback --pointer artifacts/active.json
```

For first activation use a successful gate report comparing incumbent and candidate; activation records incumbent as previous version. Rejected feedback uses `decision:"rejected_ood"`, `labels:[]` and is exported separately, never added as all-negative training data. Both final-test and untouched-validation IDs/content hashes are blocked at collection/export/retraining. Replay retains original fit rows. Gate requires validation macro-F1 non-regression and micro-F1 loss at most .005. Artifacts are immutable; pointer updates are atomic. API reload occurs on process restart.

```powershell
python -m pip install -r requirements-bert.txt
python -m reuters_system train-bert --data data/prepared --out artifacts/bert-v1 --version bert-v1 --model-name google-bert/bert-base-uncased --epochs 3 --batch-size 8 --max-length 256 --seed 42 --parent-weight 0.3 --consistency-weight 0.1 --positive-weight-cap 10
python -m reuters_system evaluate --artifact artifacts/bert-v1 --data data/prepared --split test --out reports/bert_test.json
python -m pytest --cov=reuters_system --cov-report=term-missing --cov-report=json:reports/coverage.json
python -m ruff check src tests
python -m build
docker compose up --build
```

BERT downloads the specified pretrained checkpoint and tokenizer, then trains leaf and parent heads. For Colab GPU, use `notebooks/03_bert_colab.ipynb` with `document-classification-system-colab-source.zip`; for Kaggle, use `notebooks/Reuters_BERT_Kaggle.ipynb`. The Colab notebook defaults to `google-bert/bert-base-uncased`; change `MODEL_NAME` to a compact encoder if GPU memory is limited. BERT-tiny CPU results are recorded in `reports/RESULTS.md`; BERT-base has no reported result until the Colab notebook is actually run. Optional `--mlflow-uri http://127.0.0.1:5000` on `train` records parameters, validation metrics and artifact files. HTTP timing is separate from the in-process benchmark.
