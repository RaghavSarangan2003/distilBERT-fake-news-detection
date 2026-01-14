# Fake News Detection using DistilBERT

An end-to-end **Natural Language Processing (NLP)** project for detecting **fake vs real news articles** using **DistilBERT**, a lightweight Transformer model.  
The project emphasizes **data quality, reproducibility, and real-world inference**, following best practices used in academic research and industry ML systems.

---

## Project Overview

Fake news poses a serious challenge to information credibility and public trust.  
This project builds a **binary text classification system** that predicts whether a news article is **FAKE** or **REAL**, using a fine-tuned **DistilBERT** model.

### Key highlights
- End-to-end ML pipeline (preprocessing → training → evaluation → inference)
- Careful handling of **duplicates and data leakage**
- Strong evaluation on a held-out test set
- Interactive inference on custom news input

---

## Dataset

Each sample contains:
- `title`
- `text`
- `label` (0 = Fake, 1 = Real)

### Preprocessing steps
- Removed missing values
- Cleaned text:
  - HTML tag removal  
  - URL removal  
  - Whitespace normalization  
- Removed 1505 very short articles (< 30 words)
- Removed 8291 duplicate articles based on full text (~12% of raw data)
- Combined title and article text into a single input sequence

### Final dataset statistics
- 61,741 unique articles after deduplication
- Train / Validation / Test split:
  - Train: 49392 articles (~80%)
  - Validation: 6174 articles (~10%)
  - Test: 6175 articles (~10%)
- Stratified splits to preserve class balance

---

## Data Exploration & Preprocessing

### Before Preprocessing

The following visualization shows:
- Original class distribution
- Missing values per column
- Article length distribution

![Before Preprocessing](assets/Before_preprocessing.png)

---

### After Preprocessing & Deduplication

After cleaning and deduplication:
- Duplicate articles removed
- Cleaner text-length distribution
- Class balance preserved

![After Preprocessing](assets/After_preprocessing.png)

---

## Model Architecture

- **Model**: `distilbert-base-uncased`
- **Why DistilBERT?**
  - ~40% smaller than BERT
  - Faster training and inference
  - Comparable performance for classification tasks
  - Suitable for limited GPU memory (4GB)

### Training configuration
- Max sequence length: 256 tokens
- Optimizer: AdamW
- Learning rate: 2e-5
- Batch size: 8
- Epochs: 3
- Loss: Cross-Entropy (built into HuggingFace model)

---

## Training Dynamics

The plot below shows **training loss, validation loss, and validation accuracy** across epochs.

![Training Curves](assets/training_curves.png)

**Observations**
- Rapid convergence
- Stable validation accuracy
- No signs of severe overfitting

---

## Confusion Matrix (Test Set)

The confusion matrix below summarizes model performance on the unseen test set.

![Confusion Matrix](assets/confusion_matrix.png)

The model demonstrates:
- High true positive rate
- Low false positives and false negatives
- Strong generalization ability

---

## Results

### Test Set Performance

| Metric    | Score      |
|-----------|------------|
| Accuracy  | **99.06%** |
| Precision | 0.9904     |
| Recall    | 0.9882     |
| F1-score  | 0.9893     |

The model generalizes well and shows **stable validation performance** with minimal overfitting.

---

## Inference on Custom News Articles


The project supports **interactive inference** on user-provided news.

Run:
```bash
python predict.py

```
### Recommended input format

```bash
<Headline>
<Article text (multiple sentences)>
```

### Note:
Headline-only inputs may result in overconfident but unreliable predictions.
The model performs best when provided with headline plus contextual article text, consistent with the training data.

---
## How to run
1. Install dependencies
```bash
pip install -r requirements.txt
```
2. Train the model
```bash
python src/train.py
```
3. Evaluate on the test set
```bash
python src/evaluate_test.py
```
4. Run interactive inference
```bash
python src/predict.py
```
---

## Data Source

An open source dataset from Kaggle was used.

Link: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification

---
## Why This Project Matters

Fake news detection is a real-world NLP problem with significant social impact.
This project demonstrates how modern Transformer-based models can be applied responsibly by:
- Preventing data leakage
- Handling duplicate samples
- Evaluating on unseen data
- Documenting limitations transparently

The pipeline mirrors industry and research practices used in applied NLP systems.


---
## Limitations
- The model is trained on full news articles, not headline-only inputs.
- Very short or clickbait-style headlines may lead to overconfident predictions.
- Performance may degrade on domains significantly different from the training data.


These limitations are common in real-world NLP systems and are documented intentionally.

---
## Technologies used
- Python
- PyTorch
- HuggingFace Transformers
- Scikit-learn
- Pandas
- Matplotlib
- Seaborn
- tqdm
---
## Author

Raghav Sarangan 

B.E. Computer Science Engineering

