"""Streamlit interface for SinoGrammar AI."""
import json
import streamlit as st
from src.data import DatasetError, LABELS, download_dataset
from src.model import METRICS_PATH, MODEL_PATH, load_trained_model, train_final_model

st.set_page_config(page_title="SinoGrammar AI", page_icon="🔎", layout="centered")
LABEL_INFO = {
    "M": ("Missing words", "A word or linguistic element may be missing."),
    "R": ("Redundant words", "A word or linguistic element may be unnecessary or repeated."),
    "S": ("Word selection", "A word may have been used in an unsuitable way."),
    "W": ("Word order", "The order of words may be unsuitable."),
}


@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        download_dataset()
        train_final_model()
    return load_trained_model()


st.title("SinoGrammar AI")
st.caption("An AI-Powered Chinese Grammar Error-Type Classifier")
st.write("Enter a Chinese sentence to see which of four supported grammatical error types the model predicts.")
sentence = st.text_area("Chinese sentence", placeholder="Enter a Chinese sentence here...", height=120)
if st.button("Analyze sentence", type="primary", use_container_width=True):
    text = sentence.strip()
    if not text:
        st.warning("Please enter a sentence first.")
    elif not any("\u4e00" <= char <= "\u9fff" for char in text):
        st.warning("Please enter text containing Chinese characters.")
    else:
        try:
            with st.spinner("Preparing the model and analyzing the sentence..."):
                prediction = get_model().predict([text])[0]
            labels = [label for label, value in zip(LABELS, prediction) if int(value) == 1]
            st.subheader("Model output")
            if labels:
                for label in labels:
                    name, explanation = LABEL_INFO[label]
                    st.markdown(f"**{label} — {name}**")
                    st.write(explanation)
            else:
                st.success("No errors detected")
                st.write("No grammatical error types were identified by the model.")
            st.caption("The model was not trained on clean sentences. No predicted labels do not prove that a sentence is correct.")
        except (DatasetError, FileNotFoundError, OSError, ValueError) as exc:
            st.error(f"The model could not be prepared: {exc}")

with st.expander("How it works"):
    st.write("TF-IDF converts the sentence into character n-gram features. A One-vs-Rest Linear SVM then predicts the four supported error labels.")
    st.write("This is multi-label error-type classification, not translation or automatic correction.")

st.divider()
st.subheader("Model performance")
if METRICS_PATH.exists():
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["cross_validation"]["character_ngrams"]
        a, b, c = st.columns(3)
        a.metric("Micro F1", f"{metrics['micro_f1']:.3f}")
        b.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
        c.metric("Subset accuracy", f"{metrics['subset_accuracy']:.3f}")
        st.write("Per-class F1")
        st.json(metrics["per_class_f1"])
    except (KeyError, OSError, ValueError):
        st.info("Metrics are not available yet. Run the training script.")
else:
    st.info("Measured metrics will appear after the model has been trained.")

st.caption("Research prototype. Predictions are limited to the four CMLGED error categories.")
