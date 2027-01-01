# SinoGrammar AI v2 — Model Card

## Summary

SinoGrammar AI v2 is a compact trained neural multi-label classifier for four sentence-level Chinese grammatical-error categories:

- **M** — missing words
- **R** — redundant words
- **S** — word selection
- **W** — word order

It is a genuine learned neural network, not a lookup table. It is **not** a generative language model and does not generate corrected sentences, locate exact error spans, or provide human-like reasoning.

## Intended use

Educational research and portfolio demonstration on inputs resembling the CMLGED corpus: Traditional Chinese learner writing from Taiwan.

Do not use as a certified grammar checker, high-stakes assessment, or sole basis for judging a learner's language ability.

## Training data

- Dataset: CMLGED, collected from TOCFL learner writing.
- Size: 19,546 sentence examples.
- Labels: four multi-label categories M/R/S/W.
- The dataset authors describe learners from 46 first-language backgrounds.
- Dataset source: https://github.com/NYCU-NLP/CMLGED
- Cite the 2022 paper by Lin, Chen, Lee and Tseng when using the dataset.

The official repository requests citation but does not expose a separate dataset license file. The raw corpus is not included in this project package. Do not redistribute the dataset or assume unrestricted reuse; obtain clarification from the dataset owners before commercial use or redistribution.

## Model architecture

- Character-level TF-IDF n-grams (1–3), capped at 20,000 features.
- One hidden layer with 64 ReLU units.
- Scikit-learn MLPClassifier trained with Adam.
- Four output scores for multi-label category prediction.
- Compressed joblib model artifact.

No PyTorch, GPU, external model API, or large pretrained language model is required.

## Evaluation protocol

- Five-fold evaluation using the five supplied CMLGED folds.
- Each fold is held out once for evaluation.
- For each held-out fold, thresholds are selected using an internal split of the remaining training folds.
- Normalized duplicate sentences are grouped during threshold calibration to prevent identical text appearing in both calibration partitions.
- Each label first receives an F0.5 threshold. A single shared offset is then selected on validation data to balance macro F0.5, exact label-set accuracy and predicted-label-count calibration. This specifically addresses the first run's excessive multi-label predictions while keeping calibration computationally light.
- Final deployment thresholds are calibrated on a grouped internal split of all available training examples.

This protocol does not establish generalization to other datasets, writing systems, learner populations, or Simplified Chinese.

## Known limitations

- Sentence-level category classification only.
- No exact error-span supervision.
- No corrected target sentences in CMLGED; therefore no correction-generation claim.
- Word-order detection is a particularly difficult category.
- F0.5 thresholding trades some recall for precision.
- A negative prediction does not prove a sentence is grammatically correct.
- Model scores are not calibrated confidence estimates.

## Resource profile

The workflow records actual model size, training duration and peak training-process memory in `artifacts/v2/metrics.json`. Every successful workflow records the exact model artifact size, total training/evaluation time and peak training-process memory in the evaluation JSON. These are CI training measurements; inference memory on Streamlit must be measured separately. The complete package includes the model's SHA-256 checksum and the loader verifies it before deserialization.

## Files and reproducibility

- Training: `python -m scripts.train_v2_neural`
- Package: `python -m scripts.package_v2_preview`
- Local preview: `streamlit run app_v2.py`
- Evaluation report: `artifacts/v2/metrics.json`
- Trained model: `artifacts/v2/sinogrammar_neural_v2.joblib`

The v2 code is isolated on the `development` branch. It does not alter the v1 production app on `main`.