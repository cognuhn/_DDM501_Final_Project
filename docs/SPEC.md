# Document Classification System

## Project scope

The DDM501 project uses the Reuters corpus (nltkdata/reuters on Kaggle) to compare a CPU baseline with BERT for multi-label document classification. Its scope includes hierarchical categories, out-of-domain detection and supervised model updates.

## Evidence and limits

The downloaded Kaggle archive SHA256 is 11d8d92fb38968f59e29425b7acfb1bd3bd492bae2a87eb6476a591ea994eb19. It contains two identical copies of 10,788 documents. Select only reuters/reuters/ and read ISO-8859-2, matching NLTK. Preserve the official 7,769 training and 3,019 test document identities. Topic labels are sets, not exclusive classes. There are 90 labels, 30 with fewer than ten training examples and 46 with fewer than twenty. The audit detected two duplicated label tokens, three exact cross-split duplicate text groups, and six after lowercase/whitespace normalization. Do not collapse different documents with conflicting labels into a union label set.

Corpus is English financial news, not a benchmark of enterprise emails. The benchmark has no official hierarchy or OOD labels. Define a versioned business taxonomy in the project and explicitly call it derived. OOD tests within Reuters must be labeled as held-out-topic simulation, not proof about arbitrary external domains. Continuous learning is a supervised feedback/retraining loop with evaluation gates, not self-training on predictions. Each reported measurement or deployment result requires a corresponding run record.

## Product behavior

Input JSON contains a document's text and an optional identifier. The API returns zero or more topic labels, parent business categories, deduplicated destination queues, a decision status, model version, taxonomy version, and OOD score. Empty predictions go to manual review. A separate distance gate can flag suspected OOD; a low classification score alone does not establish OOD. Invalid or very large input is rejected. Routing is represented by local queues/events; no emails are sent.

Taxonomy parents: corporate, energy, agriculture, metals, economy_finance, trade_transport, other_business. Each of the 90 labels maps to exactly one parent; this mapping is reviewed configuration, separate from Reuters ground truth. Leaf predictions imply the corresponding parent in responses. BERT uses leaf and parent heads, BCE losses and an optional hierarchy consistency penalty; report leaf metrics independently from derived parent metrics. The baseline obtains parent labels through deterministic closure.

## Models and experimental protocol

CPU baseline: TF-IDF (word unigrams/bigrams) plus one-vs-rest logistic regression. Compare fixed 0.5, a global validation-tuned threshold, and support-aware per-label thresholds; fall back to the global threshold for labels with too few validation positives. Do not silently choose top-1 when the label set is empty. Fit vectorizer only on fit documents.

BERT: start from google-bert/bert-base-uncased, not a Reuters-finetuned checkpoint. Sigmoid per label; BCEWithLogitsLoss, optionally clipped positive weights computed only on fit data; parent auxiliary loss and hierarchy penalty. Tune hyperparameters on validation, freeze choices before test. Expose epochs, batch size, maximum sequence length and seed. Save tokenizer, model, label order, taxonomy, thresholds, provenance and configuration. The Kaggle notebook documents the training procedure. GPU execution status is recorded separately.

Split the official training set into fit and validation using deterministic, group-aware multi-label balancing; duplicate normalized texts stay together, and at least one positive example of every label remains in fit. Extremely rare labels cannot be supported in every fold; report those gaps and use threshold fallback. Keep the official test as a separate input and do not use its labels for thresholding, class weighting, feedback or retraining. Main benchmark retains official identities; additionally report an audit/sensitivity subset excluding test texts seen in train. No test-based model selection.

Metrics: micro-F1, macro-F1 over all 90 labels with zero_division=0, samples-F1, Hamming loss, exact-set accuracy, per-label precision/recall/F1/support, frequent/medium/rare label slices defined from fit counts, and separate parent metrics. Benchmark p50/p95 on actual hardware and distinguish model-only from HTTP timing. Measured results are reported separately from performance targets.

OOD: train-only TF-IDF/SVD or normalized representation centroids per label; score by maximum similarity to known class centroids. Tune an ID acceptance threshold on validation and state its false-rejection budget. Provide a held-out-label protocol with disjoint proxy-unknown calibration and unseen-unknown test labels, removing complete mixed documents from known training; do not merely delete unknown labels from their rows. Report AUROC, AUPR with OOD positive, FPR at a specified TPR, ID rejection rate and mixed-document behavior. If not run, mark OOD performance unmeasured.

Continuous learning: collect human-confirmed labels in SQLite, explicitly enforce schema and prevent final-test documents from entering training by document ID and normalized content hash. Export reviewed feedback, combine it with retained training data (replay), train a challenger, compare on an untouched validation set, then promote an immutable version only if gates pass. Store audit records and retain rollback. A simple executable offline retrain/export/gate command is sufficient; do not expose arbitrary filesystem or training commands through the API.

## Engineering

Python 3.12. Keep base CPU dependencies separate from torch/transformers. FastAPI/OpenAPI; SQLite feedback and routing records; MLflow experiment tracking; Dockerfile and Docker Compose with API, MLflow, Prometheus, Grafana and Alertmanager; meaningful dashboards and alert rules. Bind local demo services to 127.0.0.1 by default. A local model artifact is required for readiness; never silently substitute a random model.

Unit, API integration, data quality and model validation tests; target >80% meaningful core coverage, but report actual coverage. CI performs lint, tests, build and artifact upload. Deployment to a local Compose host can be a separate manual workflow configured with explicit environment/secrets; do not call a build-only workflow full deployment. Include README, ARCHITECTURE, CONTRIBUTING with role placeholders, model/data cards, operating guide and a submission checklist. Contribution records identify the member and the corresponding work.

## Reporting scope

The report covers the data audit, architecture, CPU experiments, Responsible AI, the four-week schedule and assessment criteria. Verification records distinguish local runs from GPU training and deployment.
