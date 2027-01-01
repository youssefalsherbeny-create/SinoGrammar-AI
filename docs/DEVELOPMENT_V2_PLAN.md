# SinoGrammar AI v2 — Isolated Development Plan

## Release protection

- Production branch: `main`.
- Development branch: `development`.
- Streamlit production app must remain configured to deploy from `main`.
- Do not merge, rebase, or push development work to `main` until the owner has reviewed and explicitly approved the completed changes.
- All v2 experiments, model artifacts, dependencies, app changes, and tests belong on `development` until approval.

## Current v1 baseline

The existing v1 system is a multi-label sentence-level classifier trained on the CMLGED corpus:
- Labels: M (missing), R (redundant), S (selection), W (word order).
- 19,546 Traditional Chinese learner sentences.
- Four sentence-level binary labels per example.
- Current model: character TF-IDF (1–3) + One-vs-Rest LinearSVC.
- The current corpus representation used by this project does not contain character/word error spans or corrected target sentences.

The v1 classifier and its reported evaluation results must be preserved as a baseline. Do not change its metrics or claim that it performs localization or correction.

## v2 target

For a user sentence, the intended workflow is:
1. Predict one or more supported error categories.
2. Identify candidate character/word spans associated with the error.
3. Explain the likely issue in understandable language.
4. Suggest a corrected sentence when evidence supports a correction.
5. Clearly distinguish model predictions from verified linguistic facts and allow an abstain/uncertain result.

Localization and correction are separate tasks and require separate evaluation.

## Data feasibility findings

- CMLGED provides sentence-level M/R/S/W labels. Those labels alone cannot supervise exact error-span localization or sentence correction.
- A correction corpus can provide source/corrected sentence pairs. Edit alignment can derive candidate spans, but alignments can be ambiguous and are not equivalent to expert span annotations.
- Candidate public resources identified for further license/schema review:
  - MuCGEC: Chinese learner sentences with multiple human correction references.
  - YACLC: Chinese learner sentences with grammatical and fluency corrections; its repository states non-commercial research restrictions and permission requirements for broader use.
  - Chinese Word Ordering Errors Detection and Correction Corpus: a smaller Simplified Chinese word-order corpus with two corrected references, scoped to word-order edits.
  - FCGEC: a fine-grained Chinese grammatical error detection/correction corpus, but its domain and annotation distribution differ from CMLGED's learner-writing domain.

No external corpus is to be downloaded into this repository, redistributed, or used for training until its authoritative license, access conditions, schema, and compatibility have been checked.

## Proposed implementation sequence

1. Inspect candidate corpora and document license, data format, language variety, domain, annotation quality, and access requirements.
2. Build a reproducible data adapter that does not modify the v1 CMLGED loader or v1 artifacts.
3. Establish train/validation/test splits that avoid leakage and preserve source-document grouping where available.
4. Prototype edit alignment and span extraction from human correction references; mark ambiguous alignments and support abstention.
5. Train/evaluate a correction component separately from the v1 classifier.
6. Evaluate localization and correction with task-appropriate metrics and manual error analysis.
7. Add v2-only UI behind separate modules/configuration on this branch.
8. Run tests and deployment smoke tests on a separate preview app before proposing any merge.

## Acceptance gates before v2 can replace v1

- Reproducible training and evaluation.
- No test-set leakage.
- Dataset licenses and attribution documented.
- Localization evaluated separately from sentence classification.
- Correction quality evaluated against held-out human references.
- No fabricated confidence percentages; calibration is required before probabilities are shown.
- Existing v1 tests and metrics remain unchanged.
- Owner reviews the preview app and explicitly approves merging into `main`.

## Current status

Planning and dataset feasibility review only. No v2 model has been trained, no correction quality has been established, and no production app files have been changed.
