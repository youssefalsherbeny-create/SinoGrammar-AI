# SinoGrammar AI

**A Chinese learner grammar analysis research prototype**

**Live demo (v1):** https://sinogrammar-ai.streamlit.app/ — the stable production app remains on `main`. The new v2 neural preview is isolated on the `development` branch and is not a replacement for the live app.

SinoGrammar AI analyzes a Chinese learner sentence and predicts which of four annotated grammatical error categories may be present. It is a **multi-label classification** task: one sentence can receive more than one category.

> **Scope:** this project classifies error types. It does not produce corrected sentences, locate exact error spans, translate text, or certify that a sentence is grammatically correct.

## Demo capabilities

- Accepts a Chinese sentence in the Streamlit interface.
- Predicts four CMLGED categories: missing words (M), redundant words (R), word selection (S), and word order (W).
- Shows measured cross-validation metrics and per-category F1 scores.
- Uses character TF-IDF n-grams to reduce dependence on whitespace tokenization.
- Includes a word n-gram baseline for comparison.

## Model architecture

1. Load and validate the five official CMLGED folds.
2. Normalize whitespace for the character-based model.
3. Convert text into character TF-IDF n-grams (1–3).
4. Train a One-vs-Rest Linear Support Vector Classifier with balanced class weights.
5. Evaluate using the five official folds. Each fold is held out once, and its vectorizer is fitted only on the corresponding training data.
6. Fit the final model on all five folds and save the model and measured metrics.

The word n-gram baseline uses word TF-IDF n-grams (1–2). Linear SVM decision scores are not probabilities, so the application does not display confidence percentages.

## Dataset

This project uses the **Chinese Multi-Label Grammatical Error Detection (CMLGED)** corpus.

- 19,546 segmented learner sentences.
- Four binary labels: M, R, S, W.
- Five official data files: `CMLGED1.txt` through `CMLGED5.txt`.
- Official dataset repository: https://github.com/NYCU-NLP/CMLGED
- Research paper: Lin, T.-M., Chen, C.-Y., Lee, L.-H., & Tseng, Y.-H. (2022), *Evaluating the Performance of Chinese Multi-Label Grammatical Error Detection Using Deep Neural Networks*, Proceedings of the 30th International Conference on Computers in Education, pp. 524–526.

The corpus reflects Traditional Chinese learner writing in a Taiwanese context. Performance must not be assumed to generalize to Simplified Chinese, native writing, or other learner populations. The official repository requests citation but does not expose a separate dataset license file; do not redistribute the corpus or assume unrestricted reuse. The MIT license in this repository applies to this project's source code only.

## Quick start — Windows / VS Code

Use **Python 3.11.18** and **scikit-learn 1.9.1** to match the pinned model environment. These versions are pinned in CI, Render, and `requirements.txt`. Open this folder in Visual Studio Code, then open **Terminal → New Terminal**.

### 1. Create and activate a virtual environment

PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Use the prebuilt model or reproduce training

For a source checkout from GitHub, install the requirements and launch the app. If the trained model is not present locally, the app downloads the prebuilt model and checksum from the public GitHub Release `sinogrammar-model-v1` and verifies the checksum before loading it.

The official dataset is not redistributed. To reproduce the evaluation and regenerate the model from the five official CMLGED folds, run:

```powershell
python -m scripts.download_data
python -m scripts.train_model
```

Training writes `artifacts/sinogrammar_model.joblib` and regenerates `artifacts/metrics.json`. CI checks that the regenerated metrics match the committed snapshot. The CI packaging command creates `artifacts/SinoGrammar-AI-VSCode.zip` with the source, setup files, trained model, and metrics.

### 4. Launch the application

```powershell
python -m streamlit run app.py
```

Streamlit prints a local URL (normally http://localhost:8501). Open it in your browser.

## Isolated v2 neural development

The `development` branch contains a separate compact neural-classifier experiment. It does not replace v1 or change the production Streamlit app.

- Architecture: character TF-IDF features (up to 20,000) feeding a trained one-hidden-layer ReLU MLP (64 units) for four-label prediction.
- Training: scikit-learn MLPClassifier with Adam; per-label F0.5 thresholds are selected on an internal validation split, then adjusted by one shared offset to balance macro F0.5, exact-set accuracy and predicted-label-count calibration. Identical normalized sentences are grouped so duplicates cannot cross the calibration split; the held-out evaluation fold is never used to tune thresholds.
- Evaluation: five-fold held-out evaluation with aggregate and per-fold metrics.
- Resource target: no PyTorch or large language model dependency; compressed model artifact is measured after training. Actual artifact size and training time are written to `artifacts/v2/metrics.json`.
- Reproduce training after the official CMLGED files are available: `python -m scripts.train_v2_neural`.
- Build a downloadable project ZIP after training: `python -m scripts.package_v2_preview`.
- Preview locally when `artifacts/v2/` contains the trained model and metrics: `streamlit run app_v2.py`.
- The development workflow uploads a complete project ZIP and the standalone model/report as 30-day GitHub Actions artifacts. Download them from the successful v2 workflow run.
- Model details and limitations: [v2 Model Card](docs/V2_MODEL_CARD.md).

This is a genuine trained neural classifier, not a lookup table, but it is still a sentence-level classifier. It does **not** yet generate corrections or claim exact error-span localization. CMLGED contains category labels, not corrected sentence pairs or character-span annotations. Those features require an additional appropriately licensed, schema-compatible corpus and separate evaluation. The v2 workflow runs only on the `development` branch. It packages source, tests, documentation, pinned runtime requirements, the model and evaluation report into a downloadable ZIP, and uploads that ZIP as a temporary GitHub Actions artifact. Raw training data, caches, the v1 model binary and virtual environments are excluded. The artifact expires after 30 days; it is not a permanent GitHub Release and does not deploy the live app.

## Evaluation

The training pipeline writes `artifacts/metrics.json`, including:

- Micro F1 and Macro F1.
- Exact-match (subset) accuracy.
- F1 for each error category.
- Character-model versus word-baseline comparison.
- Python, scikit-learn, pandas, and joblib versions used for the run.

The most recent verified baseline run produced:

| Model | Micro F1 | Macro F1 | Exact-match accuracy |
|---|---:|---:|---:|
| Character TF-IDF | 0.507 | 0.420 | 0.197 |
| Word TF-IDF baseline | 0.499 | 0.422 | 0.189 |

**Character-model F1 by error category**

| Error category | Label | F1 |
|---|:---:|---:|
| Missing words | M | 0.528 |
| Redundant words | R | 0.368 |
| Word selection | S | 0.617 |
| Word order | W | 0.169 |

**Word order (W) is the weakest category (F1 0.169).** The current character TF-IDF plus linear classifier captures local character patterns but does not explicitly model longer-range syntactic relationships, making word-order errors harder to distinguish. This is an observed limitation, not a reason to alter or hide the measured result.

These are cross-validation results on CMLGED, not a guarantee of real-world performance. Main-branch CI retrains the model, checks that the regenerated metrics match this committed snapshot, and publishes the pretrained model as a GitHub Release asset for deployment.

## Deployment

The recommended hosting target is **Streamlit Community Cloud**. It can deploy this repository directly from GitHub using `app.py` as the entrypoint and `requirements.txt` for runtime dependencies. Select Python 3.11 in the deployment settings to match the model's training environment. The app downloads the checksum-verified pretrained model from the public GitHub Release `sinogrammar-model-v1` on first startup; it does not download the dataset or train during deployment.

See [DEPLOYMENT.md](DEPLOYMENT.md) for the exact deployment steps and post-deployment checks. A public demo URL will be added here only after deployment has completed and the live app has been tested. The existing `render.yaml` is an optional Render configuration and is not used by Streamlit Community Cloud.

## How this was built

This prototype was built in one evening with AI assistance (ChatGPT). The design, the dataset choice and every reported number were reviewed and reproduced by me.

## Project structure

```text
SinoGrammar-AI/
├── .github/workflows/ci.yml
├── .github/workflows/v2-development.yml
├── .streamlit/config.toml
├── .vscode/
├── artifacts/
│   └── metrics.json              # tracked evaluation snapshot
├── scripts/
│   ├── download_data.py
│   ├── train_model.py
│   ├── train_v2_neural.py
│   ├── package_v2_preview.py
│   └── package_project.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   ├── v2_data.py
│   └── v2_neural.py
├── tests/
│   ├── test_app.py
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_app_v2.py
│   ├── test_v2_data.py
│   └── test_v2_neural.py
├── app.py
├── app_v2.py                    # isolated neural preview
├── render.yaml
├── DEPLOYMENT.md
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── START_HERE.txt
└── README.md
```

The trained model is published as a checksum-verified GitHub Release asset rather than committed as a large binary file. CI-generated VS Code ZIP packages include the model.

## Quality checks

Run these commands before committing changes (using Python 3.11.18 and the pinned requirements):

```powershell
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m compileall -q app.py app_v2.py src scripts tests
python -m pytest -q
```

The main-branch workflow protects the v1 production pipeline. The separate v2 workflow runs lint, compilation, tests, CMLGED download, neural training, packaging, and artifact upload only for pushes or pull requests targeting `development`.

## Limitations and responsible interpretation

- The dataset has at least one annotated error category per example; it does not provide a clean-sentence class.
- If no category is predicted, that does **not** mean the sentence is error-free.
- The model cannot highlight the incorrect word, explain a precise correction, or rewrite a sentence.
- The dataset is Traditional Chinese learner writing from Taiwan; results for other varieties and populations have not been established.
- This is an educational research prototype, not a certified grammar checker or language proficiency assessment.

## License

Project source code: MIT License. The CMLGED dataset remains subject to its own terms.
