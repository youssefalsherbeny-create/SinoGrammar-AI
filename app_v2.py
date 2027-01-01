"""Separate Streamlit preview for the isolated SinoGrammar AI v2 model."""
from __future__ import annotations

import json

import streamlit as st

from src.data import LABELS
from src.v2_neural import V2_METRICS_PATH, load_v2_artifact, predict_v2

LABEL_INFO = {
    "M": ("Missing words", "A word or grammatical element may be missing."),
    "R": ("Redundant words", "A word or grammatical element may be unnecessary."),
    "S": ("Word selection", "A word may have been used in an unsuitable way."),
    "W": ("Word order", "The order of words may be unsuitable."),
}


@st.cache_resource(show_spinner=False)
def get_v2_artifact():
    return load_v2_artifact()


def contains_chinese(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def main() -> None:
    st.set_page_config(
        page_title="SinoGrammar AI · Neural Preview", page_icon="🧠",
        layout="centered",
    )
    st.title("SinoGrammar AI")
    st.subheader("Neural v2 · Development preview")
    st.caption(
        "A compact neural network trained on Chinese learner sentence labels. "
        "This preview is isolated from the live v1 application."
    )
    st.warning(
        "Research preview: sentence-level error classification only. "
        "Exact span highlighting and correction are not included yet."
    )
    try:
        artifact = get_v2_artifact()
    except FileNotFoundError as exc:
        st.info(
            "The neural model has not been trained and packaged yet. "
            "Build it with python -m scripts.train_v2_neural."
        )
        st.code(str(exc))
        st.stop()
    st.caption(f"Architecture: {artifact['architecture']}")
    sentence = st.text_area(
        "Chinese learner sentence", placeholder="Paste a Chinese sentence…",
        height=130,
    )
    if st.button("Analyze with neural model", type="primary", use_container_width=True):
        cleaned = sentence.strip()
        if not cleaned:
            st.warning("Enter a sentence first.")
        elif not contains_chinese(cleaned):
            st.warning("The input must contain Chinese characters.")
        else:
            with st.spinner("Running neural inference…"):
                result = predict_v2(artifact, [cleaned])[0]
            st.markdown("### Predicted categories")
            if result["labels"]:
                for label in result["labels"]:
                    title, description = LABEL_INFO[label]
                    st.markdown(f"**{label} · {title}**")
                    st.write(description)
            else:
                st.info(
                    "No supported category crossed its calibrated threshold. "
                    "This does not prove that the sentence is correct."
                )
            with st.expander("Model scores (not calibrated certainty)"):
                st.dataframe(
                    [
                        {
                            "Category": LABEL_INFO[label][0],
                            "Score": round(result["scores"][label], 4),
                            "Decision threshold": round(artifact["thresholds"][index], 4),
                        }
                        for index, label in enumerate(LABELS)
                    ],
                    hide_index=True, use_container_width=True,
                )
    if V2_METRICS_PATH.is_file():
        try:
            metrics = json.loads(V2_METRICS_PATH.read_text(encoding="utf-8"))
            st.divider()
            st.markdown("### Held-out evaluation")
            evaluation = metrics["cross_validation"]["aggregate"]
            first, second, third = st.columns(3)
            first.metric("Micro F1", f"{evaluation['micro_f1']:.3f}")
            second.metric("Macro F1", f"{evaluation['macro_f1']:.3f}")
            third.metric("Subset accuracy", f"{evaluation['subset_accuracy']:.3f}")
            st.caption(
                f"Five-fold evaluation · {evaluation['samples']:,} held-out examples · "
                f"Model artifact: {metrics['training']['artifact_megabytes']:.2f} MB"
            )
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            st.warning("The evaluation report could not be read.")
    st.divider()
    st.caption(
        "Development branch only. The original v1 app and production deployment "
        "are intentionally unchanged."
    )


if __name__ == "__main__":
    main()
