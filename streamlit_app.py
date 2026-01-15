import streamlit as st
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

MODEL_PATH = "best_model"

@st.cache(allow_output_mutation=True)
def load_model():
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict(text, tokenizer, model, device):
    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=256,
        return_tensors="pt"
    )

    encoding = {k: v.to(device) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = model(**encoding)
        probs = torch.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    label = "REAL" if pred == 1 else "FAKE"
    confidence = probs[0][pred].item()
    if confidence < 0.8:
        label = "UNCERTAIN"
    return label, confidence


st.set_page_config(page_title="Fake News Detection", layout="centered")

st.title("Fake News Detection demonstration using DistilBERT")
st.write("Enter a news headline and article text to classify it as REAL or FAKE.")

headline = st.text_input("News Headline")
article = st.text_area("News Article", height=250)

if st.button("Predict"):
    if headline.strip() == "" or article.strip() == "":
        st.warning("Please enter both headline and article text.")
    else:
        st.warning(
            "This system performs text-based classification, not factual verification."
            "Predictions are based on linguistic patterns learned from historical data and may not reflect the actual "
            "truthfulness of the news. "
            "For low-confidence predictions, manual verification is strongly recommended."
        )

        tokenizer, model, device = load_model()
        combined_text = headline + " [SEP] " + article
        label, confidence = predict(combined_text, tokenizer, model, device)
        if confidence < 0.8:
            st.warning("Prediction uncertain. Manual verification recommended.")
        st.subheader(f"Prediction: {label}")
        st.write(f"Confidence: {confidence:.2f}")

