# SinoGrammar AI

**An AI-Powered Chinese Grammar Error-Type Classifier**

SinoGrammar AI is a machine-learning research prototype that predicts which of four annotated grammatical error types may be present in a Chinese learner sentence. This is a multi-label task: a sentence can receive more than one label.

It does not translate sentences, teach vocabulary, locate exact error spans, or generate corrections.

## Supported labels

| Label | Meaning |
|---|---|
| M | Missing words |
| R | Redundant words |
| S | Word selection |
| W | Word order |

## Method

1. Download the five official CMLGED data folds.
2. Normalize whitespace in character-model inputs so segmented corpus sentences and ordinary unsegmented user input are represented consistently.
3. Convert sentence text into TF-IDF character n-gram features.
4. Train a One-vs-Rest Linear Support Vector Machine (Linear SVM).
5. Evaluate with five-fold cross-validation.
6. Fit a final model on all five folds for the demo app.

The primary model uses character n-grams (1, 3). A word n-gram (1, 2) model is evaluated as a secondary comparison. Each TF-IDF vectorizer is fitted only on its training folds to avoid cross-validation leakage.

Linear SVM decision scores are not probabilities. The app does not display confidence percentages.

## Dataset

This project uses the Chinese Multi-Label Grammatical Error Detection (CMLGED) corpus: 19,546 segmented learner sentences with four binary error-type labels.

- Official repository: https://github.com/NYCU-NLP/CMLGED
- Files: CMLGED1.txt through CMLGED5.txt
- Paper: Tzu-Mi Lin, Chao-Yi Chen, Lung-Hao Lee, and Yuen-Hsien Tseng (2022), Evaluating the Performance of Chinese Multi-Label Grammatical Error Detection Using Deep Neural Networks, Proceedings of the 30th International Conference on Computers in Education, pp. 524–526.

The corpus is based on Taiwanese learner writing and uses Traditional Chinese. Results should not be assumed to generalize to Simplified Chinese, native writing, or every learner population.

The raw dataset files are downloaded when needed and are excluded from this repository. The downloader validates required columns, non-empty sentences, binary labels, and the presence of at least one annotated label per row. This project does not redistribute the dataset. Consult the original repository and paper for dataset terms and citation requirements.

## Run locally

Requires Python 3.10 or newer.

~~~bash
git clone https://github.com/youssefalsherbeny-create/SinoGrammar-AI.git
cd SinoGrammar-AI
python -m venv .venv
~~~

Activate the environment:

- Windows PowerShell: .venv/Scripts/Activate.ps1
- macOS/Linux: source .venv/bin/activate

Install, download, and train:

~~~bash
python -m pip install -r requirements.txt
python -m scripts.download_data
python -m scripts.train_model
~~~

Start the website:

~~~bash
streamlit run app.py
~~~

If no trained model exists, the app downloads the official folds and trains on first use. The first start may take longer and requires an internet connection.

## Evaluation

Training writes measured results to artifacts/metrics.json:

- Micro F1
- Macro F1
- Subset accuracy
- F1 for each label
- Character n-gram versus word n-gram comparison

No performance figures are hard-coded here. Report results only after a successful training run. GitHub Actions runs the test suite, downloads and validates the dataset, trains and evaluates the model, and uploads the model and metrics as workflow artifacts. The workflow must complete successfully before its metrics should be reported.

## Limitations

- Every CMLGED example has at least one annotated error type. There is no clean-sentence class.
- If the model predicts no labels, “No errors detected” describes the model output only; it does not prove the sentence is correct.
- The model predicts error categories only. It does not identify the exact incorrect word, explain a correction, or rewrite the sentence.
- The corpus uses Traditional Chinese learner text from a Taiwanese context; performance on other varieties and domains has not been established.
- This is a research prototype, not a certified grammar assessment tool.

## Project structure

~~~text
SinoGrammar-AI/
├── app.py
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data.py
│   └── model.py
├── scripts/
│   ├── download_data.py
│   └── train_model.py
└── tests/
    ├── test_data.py
    └── test_model.py
~~~

## Citation

Lin, T.-M., Chen, C.-Y., Lee, L.-H., & Tseng, Y.-H. (2022). Evaluating the Performance of Chinese Multi-Label Grammatical Error Detection Using Deep Neural Networks. Proceedings of the 30th International Conference on Computers in Education, 524–526.

## Code license

The project source code is provided under the MIT License. This code license does not grant rights to redistribute the CMLGED dataset.
