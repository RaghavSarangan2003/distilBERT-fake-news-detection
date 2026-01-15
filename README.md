# Fake News Detection using DistilBERT

An end-to-end **Natural Language Processing (NLP)** project for detecting fake vs real news articles using **DistilBERT**, a lightweight Transformer model.  
The project emphasizes data quality, reproducibility, and real-world inference, following best practices used in academic research and industry ML systems.

---

## Project Overview

Fake news poses a serious challenge to information credibility and public trust.  
This project builds a binary text classification system that predicts whether a news article is FAKE or REAL, using a fine-tuned **DistilBERT** model.

### Key highlights
- End-to-end ML pipeline (preprocessing → training → evaluation → inference)
- Careful handling of duplicates and data leakage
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

### After Preprocessing

After cleaning:
- Duplicate articles removed
- Cleaner text-length distribution
- Class balance preserved

![After Preprocessing](assets/After_preprocessing.png)

---

## System Architecture

![System Architecture](assets/architecture_diagram.png)

---

## Model Architecture

- Model: `distilbert-base-uncased`
- Why DistilBERT?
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

The plot below shows training loss, validation loss, and validation accuracy across epochs.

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

The model generalizes well and shows stable validation performance with minimal overfitting.

---

## Inference On Custom News Articles


The project supports interactive inference on user-provided news.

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
## System Specifications Used For Training

The training of this model was performed with the following system specifications:

- CPU: AMD Ryzen 5 4600H with Radeon Graphics (3.00 GHz)
- RAM: 16 GB 
- Storage: 1 TB HDD
- GPU: NVIDIA GeForce GTX 1650 Ti
---
## Project Folder Structure
The following is the folder structure for this project:

![Project Folder Structure](assets/folder_structure.png)

---

## How To Run

1. Install dependencies
```bash
pip install -r requirements.txt
```
2. Preprocess the dataset and split it into train.csv, val.csv and test.csv
```bash
 python src/preprocess.py
```
3. Train the model
```bash
python src/train.py
```
4. Evaluate on the test set
```bash
python src/evaluate_test.py
```
5. Run interactive inference
```bash
python src/predict.py
```
### Note:
If the model is to be trained using a GPU, download the appropriate CUDA toolkit version that corresponds to the 
PyTorch version that is being used and run the setup for it. This training uses:
- PyTorch version:  2.7.1 
- CUDA toolkit version 11.8.0

You can find more information in the official PyTorch website regarding compatible PyTorch and CUDA toolkit versions.
- Official PyTorch website: https://pytorch.org
- NVIDIA toolkit archive: https://developer.nvidia.com/cuda-toolkit-archive

Without this, the model will not be trained using GPU.

---
## Streamlit Web Application

This project includes an interactive Streamlit web application that allows users to classify custom news articles as 
FAKE, REAL, or UNCERTAIN using the trained DistilBERT model.

The web interface is a demo designed to simulate real-world usage, where users may input arbitrary headlines and 
multi-paragraph news content. This demo highlights real-world limitations of dataset-trained fake news classifiers.

---

### Application Features

- User-friendly web interface
- Accepts:
  - News headline
  - Multi-paragraph article text
- Displays:
  - Predicted label: FAKE, REAL, or UNCERTAIN
  - Confidence score from the model
- Confidence-aware decision logic:
  - Predictions with confidence < 0.80 are marked as UNCERTAIN
  - Helps reduce overconfident misclassification in ambiguous cases
- Runs on:
  - CPU (default)
  - GPU (if available)

---

### Running the Streamlit App Locally

Ensure you have installed the required dependencies:

```bash
pip install -r requirements.txt
```

Navigate to the project root directory and run:
```bash
streamlit run streamlit_app.py
```
The application will be available in the browser at: ```http://localhost:8501```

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

While the proposed system demonstrates strong performance on the benchmark dataset, several limitations should be acknowledged. These limitations are inherent to the task formulation, dataset characteristics, and model design, and are common in supervised fake news detection systems.



### 1. No Explicit Fact Verification

The model does not perform factual verification or claim checking against external knowledge sources.  
Instead, it classifies news articles based on learned linguistic, stylistic, and contextual patterns present in the training data.

As a result:
- Articles may be classified as REAL or FAKE based on writing style rather than factual correctness.
- Well-written misinformation or deceptive content may be confidently misclassified as REAL.
- The system does not validate claims against trusted news outlets, knowledge graphs, or fact-checking databases.

This limitation is inherent to the dataset and task formulation and distinguishes fake news classification from true fact-checking.



### 2. Style-Based Bias in Predictions

The model primarily learns correlations in:
- Narrative structure
- Tone and formality
- Use of named entities
- Common journalistic phrasing

Consequently, articles that closely resemble legitimate news reporting in style may be classified as REAL even if 
their content is misleading or false.



### 3. Inability to Detect Satire or Parody

The model does not explicitly detect satire, parody, or humorous content.

As a result:
- Satirical or sarcastic articles written in a narrative format may be confidently misclassified as REAL.
- Informal or exaggerated language alone is insufficient for the model to identify non-news intent.

This limitation arises due to the absence of explicit satire annotations in the training dataset and the 
binary nature of the classification task.



### 4. Dataset Dependency and Generalization Limits

The model’s behavior is strongly influenced by the characteristics of the dataset used for training.

Potential issues include:
- Publisher or source bias
- Temporal bias (news styles evolve over time)
- Limited coverage of novel misinformation patterns

As a result, performance on unseen datasets or emerging news topics may differ from the reported test results.



### 5. Confidence Does Not Imply Truth

High confidence scores produced by the model reflect similarity to training examples, not factual certainty.

In particular:
- A confidence score close to 1.0 indicates strong alignment with learned patterns.
- It does not guarantee that the article is factually accurate or trustworthy.

To mitigate this risk, a confidence-based abstention mechanism was introduced during inference.



### 6. Confidence-Based Abstention Trade-Off

Predictions with confidence below a fixed threshold (0.8) are labeled as `UNCERTAIN` to avoid overconfident decisions 
on ambiguous inputs.

While this improves reliability and safety:
- Some articles may require manual review
- The system may abstain even when a correct binary prediction is possible

This represents a deliberate trade-off between coverage and trustworthiness.



### 7. Fixed Sequence Length Truncation

Articles longer than the maximum sequence length (256 tokens) are truncated during tokenization.

As a result:
- Important contextual information appearing later in long articles may be omitted
- The model’s decision is based only on the truncated portion of the text

This choice was made to balance computational efficiency and model stability on limited hardware.

---

These limitations highlight that the proposed system is a pattern-based fake news classifier, not a comprehensive misinformation verification engine.

The model is best suited for screening and prioritization, and its predictions should be interpreted as decision support
rather than definitive judgments.

Future work could address these limitations by integrating fact-checking mechanisms, source credibility modeling, 
satire detection, and probability calibration techniques.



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

