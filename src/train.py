"""
Script for training the model.
"""

import torch
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from dataset import FakeNewsDataset
from tqdm import tqdm
import config

BATCH_SIZE = config.BATCH_SIZE_train
EPOCHS = config.EPOCHS


def train_one_epoch(model, dataloader, optimizer, device):
    """
    :param model: DistillBERT model object.
    :param dataloader: The DataLoader for training.
    :param optimizer: The optimizer required for training.
    :param device: The device (CPU/GPU) to train the model on.
    :return: Training loss.
    """
    model.train()
    total_loss = 0

    for step, batch in enumerate(tqdm(dataloader, desc="Training", leave=False)):

        optimizer.zero_grad()

        outputs = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["labels"].to(device)
        )

        loss = outputs.loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    """
    :param model: DistillBERT model object.
    :param dataloader: The DataLoader for validation.
    :param device: The device (CPU/GPU) to train the model on.
    :return: Validation loss and validation accuracy.
    """
    model.eval()
    correct, total, total_loss = 0, 0, 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation", leave=False):
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device)
            )

            preds = outputs.logits.argmax(dim=1)
            correct += (preds == batch["labels"].to(device)).sum().item()
            total += batch["labels"].size(0)
            total_loss += outputs.loss.item()

    return total_loss / len(dataloader), correct / total


def plot_metrics(train_losses, val_losses, val_accuracies):
    """
    :param train_losses: Training loss of each epoch as list.
    :param val_losses: Validation loss of each epoch as list.
    :param val_accuracies: Validation accuracy of each epoch as list.
    :functionality: Plot the metrics of training and validation.
    """
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(12, 5))

    # ---- Loss plot ----
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label="Training Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True)

    # ---- Accuracy plot ----
    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_accuracies, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Validation Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi = 300)
    plt.close()

def main():
    """
    :functionality: main function for train.py.
    """
    train_losses = []
    val_losses = []
    val_accuracies = []

    best_val_acc = 0.0

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    train_df = pd.read_csv(config.train_csv_path)
    val_df = pd.read_csv(config.validation_csv_path)

    train_dataset = FakeNewsDataset(
        train_df["text"].tolist(),
        train_df["label"].tolist(),
        tokenizer
    )

    val_dataset = FakeNewsDataset(
        val_df["text"].tolist(),
        val_df["label"].tolist(),
        tokenizer
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print("Using device: ", device)

    optimizer = optim.AdamW(model.parameters(), lr=2e-5)

    print("Starting training...")

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_acc:.4f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print("New best model found. Saving...")
            model.save_pretrained("best_model")
            tokenizer.save_pretrained("best_model")

    pd.DataFrame({
        "train_loss": train_losses,
        "val_loss": val_losses,
        "val_accuracy": val_accuracies
    }).to_csv("../training_metrics.csv", index=False)

    print(f"Best Validation Accuracy: {best_val_acc:.4f}")
    plot_metrics(train_losses, val_losses, val_accuracies)


if __name__ == "__main__":
    main()
