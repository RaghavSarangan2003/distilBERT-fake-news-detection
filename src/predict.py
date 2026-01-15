"""
Script for inference on custom news articles given by user.
"""

import torch
import sys
import config
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

def predict_news(text):
    """
    :param text: text of the article.
    :return: output label and confidence score.
    """
    tokenizer = DistilBertTokenizerFast.from_pretrained(config.MODEL_PATH)
    model = DistilBertForSequenceClassification.from_pretrained(config.MODEL_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # Tokenize input
    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=256,
        return_tensors="pt"
    )

    encoding = {k: v.to(device) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = model(**encoding)
        probs = torch.softmax(outputs.logits, dim=1)
        prediction = torch.argmax(probs, dim=1).item()

    label = "REAL" if prediction == 1 else "FAKE"
    confidence = probs[0][prediction].item()
    if confidence < 0.8:
        label = "UNCERTAIN"

    return label, confidence


if __name__ == "__main__":
    print("\nPaste the full article. Press Ctrl+Z + Enter (Windows) or Ctrl+D (Linux/macOS) when done:\n")
    news_text = sys.stdin.read().strip()

    label, confidence = predict_news(news_text)

    print("\n===== PREDICTION =====")
    print(f"Prediction : {label}")
    print(f"Confidence : {confidence:.2f}")
