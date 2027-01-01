# SinoGrammar AI v2 — Isolated Development Plan

## Release protection

- Production branch: `main`.
- Development branch: `development`.
- The existing Streamlit production app must remain configured to deploy from `main`.
- Never merge, rebase, or push v2 work to `main` without the owner's explicit approval.
- All v2 code, experiments, model artifacts, dependencies, and tests stay on `development` until approval.

## v1 baseline (preserve unchanged)

- Dataset: CMLGED, 19,546 Traditional Chinese learner sentences.
- Labels: M (missing), R (redundant), S (selection), W (word order).
- Model: character TF-IDF n-grams (1–3) + One-vs-Rest LinearSVC.
- Task: sentence-level multi-label classification only.
- Current CMLGED representation has no exact error-span annotations or corrected target sentence for each row.

Keep all v1 metrics, code, model assets, and app behavior unchanged. Never describe v1 as performing span localization or correction.

## v2 product target

For an input sentence:
1. Detect supported error categories.
2. Identify candidate character/token spans, with an explicit uncertain/abstain state.
3. Explain the evidence in accessible language.
4. Generate a corrected sentence only when the model has sufficient evidence.
5. Show that localization and correction are model predictions, not guaranteed linguistic truth.

Classification, localization, and correction are distinct tasks and must be evaluated separately.

## Research review: datasets and permissions

### FCGEC — best currently inspectable candidate for a research prototype

Official repository: https://github.com/xlxwalex/FCGEC

The authors report 41,340 sentences, with 36,340 train / 2,000 validation / 3,000 test. The corpus uses native-speaker material (school exam sentences and news aggregation sources), not primarily Chinese-as-a-foreign-language learner writing. It includes error detection, seven-way type identification, and correction. The authors also document a filtered training file to address source overlap/leakage with validation and test sets.

Important limitation: the repository's README explicitly says FCGEC data may be used only for non-commercial academic research. The repository advertises an Apache-2.0 code license, but that must not be misread as making the corpus commercially reusable. Do not redistribute the corpus or bundle it in this project. If the project is ever used commercially, obtain permission or replace the dataset.

The seven FCGEC error types do not map one-to-one to CMLGED's four M/R/S/W labels. Treat FCGEC as a correction/localization research source, not as a source of automatically interchangeable CMLGED labels. Expect domain and script/variety differences.

### MuCGEC — promising learner-domain evaluation source, but access conditions need care

Official repository: https://github.com/HillZhang1999/MuCGEC

Its published description reports multi-source Chinese learner sentences with multiple human correction references. The public README describes a development set with references and a test set without references; it also says overlapping training sentences must be filtered. The repository points to data-sharing/access arrangements and an external download source. Do not assume that public GitHub code means unrestricted training-data redistribution or unrestricted use. Do not download or train on it until its data agreement and source terms are verified.

### YACLC and other corpora

YACLC has been described as learner writing with correction annotations, but use conditions require explicit review and may restrict use beyond non-commercial research. Do not use it until the authoritative terms and access process are verified.

### Decision

- FCGEC is the first candidate to prototype against, strictly for non-commercial academic research and without redistributing its data.
- MuCGEC is a later candidate only after its data agreement/access terms are verified.
- Do not combine corpora blindly. Record script variety, learner/native domain, annotation schema, and split provenance.
- Do not download external datasets into this repository until the adapter and license notes are ready. The v1 CMLGED source remains untouched.

## Model strategy: genuine learned inference, not lookup

A table of memorized examples or nearest-neighbor retrieval is not an acceptable v2 model.

The intended system is a learned neural correction model that takes an unseen sentence as input and generates a candidate correction. Error localization can be derived from source-vs-generated-output edit alignment, but this is a candidate explanation, not a gold span annotation. Ambiguous alignments must be marked uncertain.

Candidate open-weight model for feasibility testing: `shibing624/chinese-text-correction-1.5b` (model card advertises Apache-2.0 and a Qwen2.5-1.5B-Instruct base). This is a genuine pretrained generative model, but it is not yet selected or integrated. Verify the model card, upstream base-model terms, actual artifact size, inference requirements, and deployment compatibility before use. A 1.5B model may exceed the memory/latency limits of free Streamlit Community Cloud; free hosting must not be promised until load and latency tests pass.

A model that generates language is not automatically reliable or explainable. Avoid claiming human-like reasoning or guaranteed correctness. Use constrained task prompts/decoding, preserve the original sentence, support abstention, and evaluate on held-out data.

## Implementation sequence

1. Finish dataset/license/schema review and record the chosen legal use.
2. Build a separate v2 data adapter; never change the v1 loader or model.
3. Use the official filtered train split where provided; verify duplicates and source leakage.
4. Create reproducible validation and held-out test protocols.
5. Prototype a neural correction model and measure real inference memory/latency.
6. Derive candidate spans by source-output alignment; manually inspect ambiguous edits.
7. Evaluate correction with the corpus' recommended scorer (including character-level F0.5 where appropriate), plus exact match and human error analysis. Evaluate localization separately.
8. Add a v2-only interface that displays categories, candidate spans, explanation, correction, and uncertainty.
9. Run regression tests and a separate preview deployment. Only after owner review may v2 be proposed for merge.

## Acceptance gates

- Reproducible code, data preparation, and evaluation.
- No train/test leakage.
- Data/model licenses and attribution documented.
- Baseline comparisons against v1 and published/available baselines where comparable.
- Correction and localization metrics reported separately.
- No made-up confidence percentages; probabilities only after calibration.
- Test cases include correct sentences, ambiguous sentences, and no-change cases to measure over-correction.
- v1 CI and metrics remain unchanged.
- Owner reviews and explicitly approves any production merge.

## Current status (2027-01-01)

- The isolated `development` branch exists.
- Research review has identified FCGEC as a possible non-commercial academic research corpus, with explicit restrictions; MuCGEC/YACLC remain pending terms verification.
- No dataset has been copied into this repository.
- A compact v2 neural classifier has been trained and evaluated on the five CMLGED folds; it remains an experimental classifier, not a correction model.
- The latest source includes precision-oriented joint threshold calibration, duplicate-safe calibration splits, model SHA-256 verification, and a downloadable package workflow.
- The CMLGED corpus is not included in the repository or downloadable project package. Its public repository requests citation but does not show a separate dataset license file; do not assume unrestricted redistribution or commercial use.
- No production files, `main`, or the existing Streamlit app have been changed.


## Implementation update — compact neural classifier (2027-01-01)

A first v2 implementation is now committed on the isolated development branch:

- Character n-gram TF-IDF front-end capped at 20,000 features.
- One-hidden-layer, 64-unit ReLU MLP trained with Adam, using the existing scikit-learn dependency (no PyTorch or large-model download).
- Four-output multi-label prediction for M/R/S/W.
- Per-label F0.5 thresholds plus a shared validation-tuned offset balancing macro F0.5, exact-set accuracy, and predicted-label-count calibration; normalized duplicate sentences are grouped so they cannot cross the calibration split.
- Five-fold held-out evaluation, per-fold reporting, compressed model artifact, and measured artifact size/training time.
- Separate preview entrypoint (app_v2.py) and separate development workflow.
- Lint, compilation, unit tests, dataset download, model training and artifact packaging are checked by the isolated GitHub Actions workflow. The latest workflow run must pass before the package is considered ready.

This first increment intentionally does not claim correction or exact span localization. CMLGED does not contain the corrected targets or span annotations needed to train those tasks responsibly. A follow-on correction/localization model requires a separate dataset permission review, schema adapter, and held-out evaluation. No extra runtime dependency or large pretrained model has been added.

The model is a real learned neural network, not a lookup table. It is not a generative LLM and should be described accurately as a compact neural multi-label classifier. Do not claim that it generates corrections or performs human-like reasoning.

## Final review gate

- Confirm the latest full workflow succeeds, including package creation and upload.
- Inspect the new held-out metrics against the v1 baseline; do not claim the neural model is superior unless the measured metrics support it.
- Inspect model size, training memory and the checksum-protected package.
- Keep v1 as the production app until v2 has been tested in a separate preview deployment and reviewed by the owner.
- Do not merge or switch the production app without explicit owner approval.
