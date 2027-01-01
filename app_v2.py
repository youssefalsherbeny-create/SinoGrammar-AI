"""Separate Streamlit preview for the isolated SinoGrammar AI v2 model."""
from __future__ import annotations

import json

import streamlit as st

from src.data import LABELS
from src.model import METRICS_PATH, load_trained_model
from src.v2_neural import V2_METRICS_PATH, load_v2_artifact, predict_v2

LABEL_INFO = {
    "M": ("Missing words", "A word or grammatical element may be missing."),
    "R": ("Redundant words", "A word or grammatical element may be unnecessary."),
    "S": ("Word selection", "A word may have been used in an unsuitable way."),
    "W": ("Word order", "The order of words may be unsuitable."),
}


def contains_chinese(text: str) -> bool:
    """Return whether text contains at least one CJK Unified Ideograph."""
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def apply_visual_theme() -> None:
    """Apply a lightweight, local CSS theme without external assets or fonts."""
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            --sg-ink: #edf4ff;
            --sg-muted: #a8b8cc;
            --sg-cyan: #67d8ee;
            --sg-blue: #6e9dff;
            --sg-panel: rgba(15, 29, 49, .76);
            --sg-border: rgba(153, 190, 226, .16);
        }
        .stApp {
            background:
                radial-gradient(ellipse at 12% 4%, rgba(37, 111, 160, .25), transparent 36%),
                radial-gradient(ellipse at 92% 18%, rgba(73, 86, 171, .20), transparent 34%),
                linear-gradient(145deg, #07111f 0%, #0a1728 48%, #0b1220 100%);
            color: var(--sg-ink);
        }
        [data-testid="stHeader"] { background: rgba(7, 17, 31, .45); }
        [data-testid="stAppViewContainer"] > .main .block-container {
            max-width: 1080px;
            padding-top: 2.2rem;
            padding-bottom: 3.2rem;
        }
        h1, h2, h3 { letter-spacing: -.025em; }
        h1 {
            font-weight: 750 !important;
            color: #f4f8ff !important;
            line-height: 1.08 !important;
        }
        [data-testid="stCaptionContainer"] p,
        .stMarkdown small { color: var(--sg-muted); }
        .sg-hero {
            position: relative;
            overflow: hidden;
            padding: 1.45rem 1.6rem 1.55rem;
            margin: .15rem 0 1.25rem;
            border: 1px solid var(--sg-border);
            border-radius: 22px;
            background: linear-gradient(115deg, rgba(20, 48, 73, .92), rgba(20, 31, 59, .82));
            box-shadow: 0 18px 55px rgba(0, 0, 0, .20);
        }
        .sg-hero:after {
            content: "";
            position: absolute;
            width: 230px;
            height: 230px;
            right: -75px;
            top: -115px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(103, 216, 238, .22), transparent 68%);
            pointer-events: none;
        }
        .sg-eyebrow {
            display: inline-block;
            margin-bottom: .65rem;
            padding: .28rem .65rem;
            border: 1px solid rgba(103, 216, 238, .34);
            border-radius: 999px;
            color: #9ceafa;
            background: rgba(103, 216, 238, .08);
            font-size: .76rem;
            font-weight: 700;
            letter-spacing: .09em;
            text-transform: uppercase;
        }
        .sg-hero-title {
            margin: 0;
            color: #f5f9ff;
            font-size: clamp(1.8rem, 4vw, 2.65rem);
            font-weight: 780;
            letter-spacing: -.045em;
        }
        .sg-hero-copy {
            max-width: 700px;
            margin: .65rem 0 0;
            color: #c0d1e5;
            font-size: 1rem;
            line-height: 1.65;
        }
        [data-testid="stTextArea"] textarea {
            border: 1px solid rgba(134, 177, 218, .28);
            border-radius: 14px;
            background: rgba(6, 17, 31, .72);
            color: #f1f7ff;
            line-height: 1.7;
        }
        [data-testid="stTextArea"] textarea:focus {
            border-color: var(--sg-cyan);
            box-shadow: 0 0 0 1px rgba(103, 216, 238, .28);
        }
        .stButton > button {
            min-height: 3rem;
            border: 1px solid rgba(119, 213, 235, .45);
            border-radius: 12px;
            color: #061522;
            background: linear-gradient(105deg, #7ce1eb, #8fb8ff);
            font-weight: 750;
            transition: filter .15s ease, transform .15s ease;
        }
        .stButton > button:hover { filter: brightness(1.07); transform: translateY(-1px); }
        [data-testid="stMetric"] {
            padding: .85rem 1rem;
            border: 1px solid var(--sg-border);
            border-radius: 15px;
            background: var(--sg-panel);
        }
        [data-testid="stExpander"] {
            border: 1px solid var(--sg-border);
            border-radius: 13px;
            background: rgba(12, 25, 42, .55);
        }
        [data-testid="stAlert"] { border-radius: 13px; }
        hr { border-color: rgba(153, 190, 226, .15); }
        @media (prefers-reduced-motion: reduce) {
            *, *:before, *:after { transition: none !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_v2_artifact():
    return load_v2_artifact()


@st.cache_resource(show_spinner=False)
def get_v1_model():
    return load_trained_model()


@st.cache_data(show_spinner=False)
def get_baseline_metrics():
    if not METRICS_PATH.is_file():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def main() -> None:
    st.set_page_config(
        page_title="SinoGrammar AI · Neural Preview",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    apply_visual_theme()

    st.markdown(
        """
        <section class="sg-hero">
          <span class="sg-eyebrow">Research preview · Neural v2</span>
          <p class="sg-hero-title">SinoGrammar AI</p>
          <p class="sg-hero-copy">
            Chinese learner grammar analysis powered by a compact neural
            multi-label classifier trained on annotated learner sentences.
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.warning(
        "Current scope: sentence-level error classification. "
        "This preview does not yet highlight exact error spans or generate corrections."
    )
    st.caption(
        "Training data: Traditional Chinese learner writing from Taiwan. "
        "Performance on Simplified Chinese and other learner populations has not been established."
    )

    with st.sidebar:
        st.markdown("### About this model")
        st.write(
            "A character-level TF-IDF representation feeds a trained neural "
            "network. Predictions are learned from the training corpus; they "
            "are not retrieved from a list of stored example sentences."
        )
        st.caption(
            "Dataset: CMLGED · Traditional Chinese learner writing from Taiwan."
        )
        st.caption(
            "A negative prediction is not proof that a sentence is error-free."
        )

    try:
        artifact = get_v2_artifact()
    except FileNotFoundError:
        st.info(
            "The neural model has not been packaged yet. "
            "Run python -m scripts.train_v2_neural after obtaining the official dataset."
        )
        st.stop()

    try:
        baseline_model = get_v1_model()
    except Exception as exc:
        baseline_model = None
        st.warning(
            "The Linear SVM reference model is unavailable; the neural model "
            "can still be tested on its own."
        )
        st.caption(f"Reference-model detail: {exc}")

    st.caption(f"Architecture: {artifact['architecture']}")
    sentence = st.text_area(
        "Chinese learner sentence",
        placeholder="Paste a Chinese sentence here…",
        height=135,
        help="The current model predicts sentence-level categories only.",
    )
    if st.button(
        "Analyze sentence",
        type="primary",
        use_container_width=True,
    ):
        cleaned = sentence.strip()
        if not cleaned:
            st.warning("Enter a sentence first.")
        elif not contains_chinese(cleaned):
            st.warning("The input must contain Chinese characters.")
        else:
            with st.spinner("Analyzing with both learned models…"):
                result = predict_v2(artifact, [cleaned])[0]
                baseline_labels = []
                if baseline_model is not None:
                    baseline_prediction = baseline_model.predict([cleaned])[0]
                    baseline_labels = [
                        label for label, value in zip(LABELS, baseline_prediction, strict=True)
                        if int(value) == 1
                    ]
            st.markdown("### Model predictions")
            columns = st.columns(2)
            with columns[0]:
                st.markdown("**Linear SVM baseline**")
                if baseline_model is None:
                    st.info("Reference model unavailable.")
                elif baseline_labels:
                    for label in baseline_labels:
                        title, description = LABEL_INFO[label]
                        st.markdown(f"**{label} · {title}**")
                        st.write(description)
                else:
                    st.info("No supported category predicted. This does not prove the sentence is correct.")
            with columns[1]:
                st.markdown("**Neural MLP model**")
                if result["labels"]:
                    for label in result["labels"]:
                        title, description = LABEL_INFO[label]
                        st.markdown(f"**{label} · {title}**")
                        st.write(description)
                else:
                    st.info("No supported category crossed its decision threshold. This does not prove the sentence is correct.")
            with st.expander("Model output scores"):
                st.caption(
                    "These are uncalibrated model scores, not verified "
                    "probabilities or guarantees of correctness."
                )
                st.dataframe(
                    [
                        {
                            "Category": LABEL_INFO[label][0],
                            "Raw score": round(result["scores"][label], 4),
                            "Decision threshold": round(
                                artifact["thresholds"][index], 4
                            ),
                        }
                        for index, label in enumerate(artifact["labels"])
                    ],
                    hide_index=True,
                    use_container_width=True,
                )

    if V2_METRICS_PATH.is_file():
        try:
            metrics = json.loads(V2_METRICS_PATH.read_text(encoding="utf-8"))
            evaluation = metrics["cross_validation"]["aggregate"]
            st.divider()
            st.markdown("### Held-out evaluation")
            st.caption(
                "Five-fold cross-validation on CMLGED. Each fold is evaluated "
                "while held out from that fold's model training."
            )
            first, second, third = st.columns(3)
            first.metric("Micro F1", f"{evaluation['micro_f1']:.3f}")
            second.metric("Macro F1", f"{evaluation['macro_f1']:.3f}")
            third.metric("Subset accuracy", f"{evaluation['subset_accuracy']:.3f}")
            fourth, fifth = st.columns(2)
            fourth.metric("Hamming loss", f"{evaluation['hamming_loss']:.3f}")
            fifth.metric("Sample F1", f"{evaluation['samples_f1']:.3f}")
            st.caption(
                f"{evaluation['samples']:,} held-out examples · "
                f"Model artifact: "
                f"{metrics['training']['artifact_megabytes']:.2f} MB · "
                f"Training and evaluation: "
                f"{metrics['training']['elapsed_seconds_including_cross_validation']:.1f}s"
            )
            peak_rss = metrics["training"].get("process_peak_rss_megabytes")
            if peak_rss is not None:
                st.caption(f"Peak training-process memory on CI runner: {peak_rss:.1f} MB")
            with st.expander("Per-category evaluation"):
                baseline_metrics = get_baseline_metrics()
                baseline = (
                    baseline_metrics["cross_validation"]["character_ngrams"]
                    if baseline_metrics is not None else None
                )
                rows = []
                for label in LABEL_INFO:
                    row = {
                        "Category": LABEL_INFO[label][0],
                        "Neural MLP F1": round(evaluation["per_class_f1"][label], 3),
                    }
                    if baseline is not None:
                        row["Linear SVM F1"] = round(baseline["per_class_f1"][label], 3)
                    rows.append(row)
                st.dataframe(rows, hide_index=True, use_container_width=True)
            baseline_metrics = get_baseline_metrics()
            if baseline_metrics is not None:
                baseline = baseline_metrics["cross_validation"]["character_ngrams"]
                st.markdown("### Comparison with the v1 baseline")
                st.dataframe(
                    [
                        {
                            "Model": "Linear SVM",
                            "Micro F1": round(baseline["micro_f1"], 3),
                            "Macro F1": round(baseline["macro_f1"], 3),
                            "Exact-match": round(baseline["subset_accuracy"], 3),
                        },
                        {
                            "Model": "Neural MLP",
                            "Micro F1": round(evaluation["micro_f1"], 3),
                            "Macro F1": round(evaluation["macro_f1"], 3),
                            "Exact-match": round(evaluation["subset_accuracy"], 3),
                        },
                    ],
                    hide_index=True,
                    use_container_width=True,
                )
                st.caption(
                    "The models trade off metrics. The neural model has higher "
                    "micro F1 in this run; the SVM baseline has higher macro F1 "
                    "and exact-match accuracy. Neither model dominates every metric."
                )
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            st.warning("The evaluation report could not be read.")

    st.divider()
    st.caption(
        "Development branch only. The original v1 app and its production "
        "deployment are intentionally unchanged."
    )


if __name__ == "__main__":
    main()
