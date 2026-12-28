import html
import os
import re

import joblib
import numpy as np
import streamlit as st

from train import main as train_model

st.set_page_config(page_title="Review Sentiment", page_icon="🎬")


@st.cache_resource
def load_model():
    if not os.path.exists("model.joblib"):
        with st.spinner("First run: downloading the data and training (a few seconds)..."):
            train_model()
    return joblib.load("model.joblib")


def contributions(model, text):
    """How much each word or word pair pushed the prediction towards positive (+) or negative (-)."""
    vectorizer, classifier = model[0], model[-1]
    row = vectorizer.transform([text])
    names = vectorizer.get_feature_names_out()
    return {names[i]: float(row[0, i] * classifier.coef_[0][i]) for i in row.nonzero()[1]}


def highlight(text, effects):
    """Wrap each word in a green (positive) or red (negative) background. All text is escaped first."""
    biggest = max((abs(v) for v in effects.values()), default=0) or 1
    pieces = []
    for part in re.split(r"(\b\w\w+\b)", text):
        value = effects.get(part.lower(), 0.0) if re.fullmatch(r"\w\w+", part) else 0.0
        strength = min(abs(value) / biggest, 1.0)
        if strength > 0.12:
            colour = "46, 160, 67" if value > 0 else "218, 54, 51"
            pieces.append(f'<span style="background: rgba({colour}, {0.15 + 0.55 * strength:.2f}); '
                          f'border-radius: 3px; padding: 0 2px">{html.escape(part)}</span>')
        else:
            pieces.append(html.escape(part))
    return "".join(pieces).replace("\n", "<br>")


st.title("🎬 Movie Review Sentiment")
st.write("Paste a movie review. The model says if it is **positive** or **negative**, and highlights the words "
         "that drove its decision.")

examples = {
    "Positive": "A wonderful film with brilliant acting and a touching story. I loved every minute of it, "
                "and the ending was perfect.",
    "Negative": "A boring, badly written mess. The acting was terrible, the jokes fell flat and I wanted to leave "
                "halfway through. A complete waste of time.",
    "Mixed": "The visuals are great and the cast is excellent, but the plot is dull and the second half is boring.",
}
choice = st.radio("Try an example or write your own:", ["Your own", *examples], horizontal=True)
text = st.text_area("Review", value=examples.get(choice, ""), height=140, max_chars=5000)

if st.button("Analyse") and text.strip():
    model = load_model()
    positive = float(model.predict_proba([text])[0][1])
    label = "Positive" if positive >= 0.5 else "Negative"
    confidence = positive if positive >= 0.5 else 1 - positive
    (st.success if label == "Positive" else st.error)(f"**{label}** ({confidence:.0%} confident)")

    effects = contributions(model, text)
    st.markdown("#### Words behind the decision")
    st.markdown(highlight(text, effects), unsafe_allow_html=True)
    st.caption("Green pushes towards positive, red towards negative. Darker means a stronger push.")

    ranked = sorted(effects.items(), key=lambda kv: kv[1])
    col1, col2 = st.columns(2)
    col1.markdown("**Most negative**")
    col1.write(", ".join(f"{w}" for w, v in ranked[:5] if v < 0) or "none")
    col2.markdown("**Most positive**")
    col2.write(", ".join(f"{w}" for w, v in ranked[::-1][:5] if v > 0) or "none")

st.caption("Trained on 2,000 movie reviews (1,000 positive, 1,000 negative). "
           "The reviews were long, so short texts are less reliable. A learning project.")
