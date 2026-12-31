# SinoGrammar AI

**A Chinese learner grammar error-type classification research prototype**

**Live demo:** Not deployed yet. A Render deployment blueprint is included; see [DEPLOYMENT.md](DEPLOYMENT.md).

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

The corpus reflects Traditional Chinese learner writing in a Taiwanese context. Performance must not be assumed to generalize to Simplified Chinese, native writing, or other learner populations. Dataset access and citation terms belong to the dataset owners; the MIT license in this repository applies to this project's source code only.

## Quick start — Windows / VS Code

Use **Python 3.11 or newer**. Open this folder in Visual Studio Code, then open **Terminal → New Terminal**.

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

### 3. Download data and train the model

For a source checkout from GitHub, the trained model is generated locally and is not checked into the repository. Run both commands below before starting the app:

```powershell
python -m scripts.download_data
python -m scripts.train_model
```

The official data is downloaded into `data/raw/`. The trained model is generated at `artifacts/sinogrammar_model.joblib`. The repository includes `artifacts/metrics.json` as a reference snapshot of the latest verified evaluation; the training command regenerates this file. The packaging command creates `artifacts/SinoGrammar-AI-VSCode.zip` with the source, setup files, model, and metrics.

### 4. Launch the application

```powershell
python -m streamlit run app.py
```

Streamlit prints a local URL (normally http://localhost:8501). Open it in your browser.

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

These are cross-validation results on CMLGED, not a guarantee of real-world performance. The workflow re-runs training and uploads the model and metrics as a GitHub Actions artifact.

## Deployment

A Render Blueprint is provided in `render.yaml`. It installs the pinned dependencies, downloads CMLGED, trains the model during the build, and then starts Streamlit. See [DEPLOYMENT.md](DEPLOYMENT.md) for the deployment steps and limitations. A public demo URL will be added here only after a deployment has completed and been tested.

## How this was built

This prototype was built in one evening with AI assistance (ChatGPT). The design, the dataset choice and every reported number were reviewed and reproduced by me.

## Project structure

```text
SinoGrammar-AI/
├── .github/workflows/ci.yml
├── .streamlit/config.toml
├── .vscode/
├── artifacts/
│   └── metrics.json              # tracked evaluation snapshot
├── scripts/
│   ├── download_data.py
│   ├── train_model.py
│   └── package_project.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   └── model.py
├── tests/
│   ├── test_data.py
│   └── test_model.py
├── app.py
├── render.yaml
├── DEPLOYMENT.md
├── requirements.txt
├── pyproject.toml
├── START_HERE.txt
└── README.md
```

The trained `sinogrammar_model.joblib` is generated locally or during deployment and is intentionally not committed to Git.

## Quality checks

Run these commands before committing changes:

```powershell
python -m ruff check .
python -m compileall -q app.py src scripts tests
python -m pytest -q
```

GitHub Actions runs the same code-style, compilation, test, dataset-download, training, and artifact-upload stages for pull requests and pushes to `main`.

## Limitations and responsible interpretation

- The dataset has at least one annotated error category per example; it does not provide a clean-sentence class.
- If no category is predicted, that does **not** mean the sentence is error-free.
- The model cannot highlight the incorrect word, explain a precise correction, or rewrite a sentence.
- The dataset is Traditional Chinese learner writing from Taiwan; results for other varieties and populations have not been established.
- This is an educational research prototype, not a certified grammar checker or language proficiency assessment.

## License

Project source code: MIT License. The CMLGED dataset remains subject to its own terms.
