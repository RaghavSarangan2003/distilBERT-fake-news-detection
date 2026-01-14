import torch
from torch.utils.data import Dataset

class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=256):

        cleaned_texts = []
        cleaned_labels = []

        for text, label in zip(texts, labels):
            if isinstance(text, str) and isinstance(label, (int, float)):
                cleaned_texts.append(text)
                cleaned_labels.append(int(label))

        self.texts = cleaned_texts
        self.labels = cleaned_labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_attention_mask=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }
