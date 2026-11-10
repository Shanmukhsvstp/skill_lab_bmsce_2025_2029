# YouTube Spam Comment Classification — Experimental Research Log

> **Purpose:** Complete technical record of dataset preparation, experimental design, model training, evaluation, and comparative analysis for three YouTube spam-comment classification architectures.
>
> **Status:** E1, E2, and E3 training completed. Shared test-set equivalence verified. Threshold analysis and further generalization experiments remain pending.

---

# 1. Project Overview

## 1.1 Objective

The objective of this project is to investigate whether incorporating video context improves YouTube spam-comment classification and whether different methods of incorporating that context affect classification performance.

Three experiments were designed using DistilBERT:

- **E1 — Comment-only classification:** Uses only the comment text.
- **E2 — Concatenated context classification:** Combines the video title and comment into one text sequence.
- **E3 — Dual-input classification with feature fusion:** Processes the video title and comment independently through a shared DistilBERT encoder and combines their learned representations before classification.

The experiments aim to answer two main research questions:

1. Does incorporating video-title context improve spam-comment classification compared with using comment text alone?
2. Does processing video titles and comments separately, followed by feature fusion, perform better than concatenating them into a single input?

The same model backbone and broadly consistent training configuration were used across experiments.

## 1.2 Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning framework | PyTorch |
| NLP framework | Hugging Face Transformers |
| Pretrained model | `distilbert-base-multilingual-cased` |
| Dataset processing | Pandas, NumPy |
| Evaluation | Scikit-learn |
| Progress monitoring | tqdm |
| Hardware acceleration | CUDA |
| GPU | NVIDIA GeForce RTX 4070 Ti |
| Operating system | Windows |
| Environment | Python virtual environment |

The experiments were executed locally. Dataset processing, model training, validation, and evaluation were performed on the local machine using GPU acceleration.

---

# 2. Dataset Preparation

## 2.1 Original Datasets

Two datasets were combined to create the classification dataset.

### Dataset A

- Approximately 45,000 records.
- Highly imbalanced distribution.
- Approximately 98% non-spam comments.
- Approximately 2% spam comments.
- Included comment information and associated video metadata.

### Dataset B

- Approximately 2,000 records.
- Approximately balanced distribution.
- Approximately 50% spam comments.
- Approximately 50% non-spam comments.

The datasets were combined to create a larger dataset with more spam examples than Dataset A originally contained.

The objective was to retain the broader range of legitimate comments from Dataset A while increasing the representation of spam comments using Dataset B.

Exact original dataset row counts and the exact number of records contributed by each dataset should be verified from the original files before publication.

## 2.2 Prepared Dataset Variants

Two dataset variants were prepared.

### Dataset 1 — Comment-only

Columns:

| Column | Description |
|---|---|
| `comment` | YouTube comment text |
| `spam` | Binary classification label |

This dataset is used by E1.

### Dataset 2 — Video title and comment

Columns:

| Column | Description |
|---|---|
| `vid_title` | Title of the YouTube video |
| `comment` | YouTube comment text |
| `spam` | Binary classification label |

This dataset is used by E2 and E3.

The same video-title-containing dataset is used for both E2 and E3 to ensure consistency between those experiments.

## 2.3 Label Encoding

The classification task is binary:

- `0` — Not spam
- `1` — Spam

## 2.4 Data Cleaning and Deduplication

During dataset preparation, duplicate comments were identified and removed.

Comment normalization was performed using:

1. Conversion to string.
2. Removal of leading and trailing whitespace.
3. Replacement of consecutive whitespace characters with a single space.
4. Case-insensitive comparison using `casefold()`.

The normalized comment text was used as the deduplication key.

An important validation step checked whether identical normalized comments had conflicting labels.

If the same normalized comment was associated with both spam and non-spam labels, the splitting script stopped instead of silently assigning an arbitrary label.

For duplicates with consistent labels, only one occurrence was retained.

The video title was not included in the deduplication key. This was intentional: identical comments should not appear in both training and test partitions simply because they are associated with different titles.

## 2.5 Train/Test Split and Data Leakage Correction

An initial test-set preparation revealed significant data leakage.

Initial inspection produced:

| Statistic | Result |
|---|---:|
| Training rows | 46,961 |
| Test rows | 1,956 |
| Unique training comments | 41,459 |
| Unique test comments | 1,741 |
| Duplicate training rows | 0 |
| Duplicate test rows | 0 |
| Unique overlapping comments | 1,740 |
| Conflicting labels among overlaps | 0 |

Almost every unique test comment appeared in the training dataset.

This made the initial test set unsuitable for independent evaluation.

### Correction

A new splitting procedure was implemented.

The procedure:

1. Backed up the original CSV files using timestamps.
2. Loaded the dataset.
3. Removed accidental unnamed CSV index columns where applicable.
4. Retained the relevant experiment columns.
5. Removed empty comments.
6. Validated binary labels.
7. Normalized comment text.
8. Checked for conflicting labels.
9. Removed duplicate comments.
10. Performed a stratified 90/10 train/test split.
11. Used `random_state=42`.
12. Saved the resulting training and test CSV files.
13. Verified that no normalized comments overlapped between training and test sets.

The same general preparation procedure was applied to E1 and E2.

The resulting E2 training partition contained 37,299 rows, while its independent test partition contained 4,145 rows.

The E2 training partition was subsequently split into training and validation subsets using a stratified 90/10 split.

### Final E2/E3 Dataset Counts

| Partition | Rows |
|---|---:|
| Training CSV before validation split | 37,299 |
| Actual model training subset | 33,569 |
| Validation subset | 3,730 |
| Independent test set | 4,145 |

The validation split used `random_state=42` and stratification based on the spam label.

The training and validation subsets together account for the 37,299-row training CSV.

### Test Set Distribution

The common test set contained:

| Class | Count | Approximate percentage |
|---|---:|---:|
| Not spam | 4,061 | 97.97% |
| Spam | 84 | 2.03% |
| **Total** | **4,145** | **100%** |

The test set is therefore highly imbalanced.

Accuracy alone is not sufficient for interpreting the results. Spam precision, spam recall, spam F1-score, and PR-AUC are especially important.

---

# 3. Common Experimental Configuration

The following configuration was used for the experiments.

| Parameter | Value |
|---|---|
| Pretrained model | `distilbert-base-multilingual-cased` |
| Number of classes | 2 |
| Maximum input length | 128 tokens for E1/E2 |
| E3 title token limit | 48 |
| E3 comment token limit | 80 |
| Total E3 token budget | 128 |
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 0.00002 (2e-5) |
| Optimizer | AdamW |
| Learning-rate scheduler | Linear schedule with warmup |
| Warmup steps | 10% of total training steps |
| Loss function | Class-weighted Cross Entropy |
| Gradient clipping | Maximum norm of 1.0 |
| Mixed precision | FP16 through CUDA autocast and GradScaler |
| Random seed | 42 |
| Validation split | 10% |
| Validation strategy | Stratified |
| Best checkpoint selection | Validation F1-score |
| Default evaluation threshold | 0.5 |

The model was trained using CUDA on an NVIDIA GeForce RTX 4070 Ti.

## 3.1 Why Class-Weighted Loss Was Used

The dataset contains substantially more non-spam examples than spam examples.

Without addressing this imbalance, a model could achieve deceptively high accuracy by predominantly predicting the majority class.

Class weights were computed using Scikit-learn's `compute_class_weight` with the balanced strategy.

The resulting weights were passed to PyTorch's `CrossEntropyLoss`.

This gives greater relative importance to mistakes involving the minority class.

## 3.2 Evaluation Metrics

The following metrics were collected:

### Accuracy

The proportion of all predictions that are correct.

### Precision

The proportion of comments predicted as spam that are actually spam.

### Recall

The proportion of actual spam comments that the model successfully detects.

### F1-score

The harmonic mean of precision and recall.

### PR-AUC

Average precision calculated from the precision-recall curve.

PR-AUC is particularly useful for this highly imbalanced classification problem because it evaluates how well the model ranks positive examples across different decision thresholds.

### Confusion Matrix

The confusion matrix is reported in the following format:

```text
[
    [TN, FP],
    [FN, TP]
]
```

Where:

- TN = True Negatives
- FP = False Positives
- FN = False Negatives
- TP = True Positives

All reported precision, recall, and F1 values refer to the spam class unless otherwise stated.

---

# 4. Experiment E1 — Comment-Only DistilBERT

## 4.1 Objective

E1 establishes the baseline performance of a transformer-based YouTube spam classifier using only the comment text.

It does not receive the video title or any additional metadata.

## 4.2 Architecture

The architecture uses:

`distilbert-base-multilingual-cased`

The input consists exclusively of comment text.

The pretrained DistilBERT model produces contextual representations, which are passed to a newly initialized binary classification head.

Conceptually:

```text
Comment
   |
   v
Tokenizer
   |
   v
DistilBERT Encoder
   |
   v
Classification Head
   |
   v
Spam / Not Spam
```

## 4.3 Training Configuration

| Parameter | Value |
|---|---|
| Input | Comment only |
| Backbone | DistilBERT multilingual |
| Maximum sequence length | 128 |
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Optimizer | AdamW |
| Loss | Class-weighted Cross Entropy |
| Mixed precision | Enabled |
| Validation checkpoint selection | Best validation F1 |

## 4.4 Final Test Results

```json
{
    "accuracy": 0.9975874547647768,
    "precision": 0.9625,
    "recall": 0.9166666666666666,
    "f1": 0.9390243902439024,
    "pr_auc": 0.9551169862463327,
    "confusion_matrix": [
        [4058, 3],
        [7, 77]
    ]
}
```

### Metric Summary

| Metric | Result |
|---|---:|
| Accuracy | 99.7587% |
| Spam precision | 96.2500% |
| Spam recall | 91.6667% |
| Spam F1-score | 93.9024% |
| PR-AUC | 95.5117% |

### Confusion Matrix

| Actual / Predicted | Not spam | Spam |
|---|---:|---:|
| Not spam | 4,058 | 3 |
| Spam | 7 | 77 |

### Interpretation

E1 correctly classified 77 of the 84 spam comments.

It incorrectly classified:

- 3 legitimate comments as spam.
- 7 spam comments as legitimate.

The model achieved high precision, indicating that most comments it flagged as spam were genuinely spam.

However, its spam recall was lower than the results obtained in E2 and E3.

This establishes a strong comment-only baseline.

---

# 5. Experiment E2 — Concatenated Video Title and Comment

## 5.1 Objective

E2 investigates whether providing video-title context improves classification performance.

Instead of processing the comment alone, the title and comment are concatenated into one input sequence.

This allows the transformer to attend to information from both fields within the same sequence.

## 5.2 Input Representation

The input was constructed using:

```python
f"Video title: {title} [SEP] Comment: {comment}"
```

Example:

```text
[CLS] Video title: How to make money online
[SEP] Comment: Subscribe to my channel and win $1000
[SEP]
```

The field labels and separator provide textual structure indicating which part represents the title and which part represents the comment.

DistilBERT does not use BERT-style token-type embeddings, but it can still learn contextual relationships from the combined sequence.

## 5.3 Architecture

```text
Video Title
      |
      |
      +------ Concatenation ------+
                                  |
Comment                           |
   |                              |
   +------------------------------+
                                  |
                                  v
                              Tokenizer
                                  |
                                  v
                         DistilBERT Encoder
                                  |
                                  v
                         Classification Head
                                  |
                                  v
                           Spam / Not Spam
```

Unlike E3, E2 does not generate separate title and comment embeddings before classification.

## 5.4 Training Configuration

| Parameter | Value |
|---|---|
| Input | Video title + comment |
| Backbone | DistilBERT multilingual |
| Maximum sequence length | 128 |
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Optimizer | AdamW |
| Loss | Class-weighted Cross Entropy |
| Mixed precision | Enabled |
| Validation checkpoint selection | Best validation F1 |

The dataset contained:

- 37,299 training CSV rows.
- 33,569 actual training examples after validation splitting.
- 3,730 validation examples.
- 4,145 test examples.

## 5.5 Training Results by Epoch

### Epoch 1

Training loss:

```text
0.1899101084345221
```

Validation metrics:

```json
{
    "loss": 0.01873724201640214,
    "accuracy": 0.995710455764075,
    "precision": 0.8241758241758241,
    "recall": 1.0,
    "f1": 0.9036144578313253,
    "pr_auc": 0.987567146836559,
    "confusion_matrix": [
        [3639, 16],
        [0, 75]
    ]
}
```

### Epoch 2

Training loss:

```text
0.029714376727580632
```

Validation metrics:

```json
{
    "loss": 0.04917546187168702,
    "accuracy": 0.9986595174262735,
    "precision": 0.9861111111111112,
    "recall": 0.9466666666666667,
    "f1": 0.9659863945578231,
    "pr_auc": 0.9957058898013145,
    "confusion_matrix": [
        [3654, 1],
        [4, 71]
    ]
}
```

### Epoch 3

Training loss:

```text
0.014801320953465091
```

Validation metrics:

```json
{
    "loss": 0.024818048247046438,
    "accuracy": 0.9986595174262735,
    "precision": 0.972972972972973,
    "recall": 0.96,
    "f1": 0.9664429530201343,
    "pr_auc": 0.9980924003311169,
    "confusion_matrix": [
        [3653, 2],
        [3, 72]
    ]
}
```

Epoch 3 achieved the highest validation F1-score and was saved as the best checkpoint.

### Validation Metric Progression

| Metric | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| Training loss | 0.18991 | 0.02971 | 0.01480 |
| Validation loss | 0.01874 | 0.04918 | 0.02482 |
| Accuracy | 99.57% | 99.87% | 99.87% |
| Precision | 82.42% | 98.61% | 97.30% |
| Recall | 100.00% | 94.67% | 96.00% |
| F1 | 90.36% | 96.60% | 96.64% |
| PR-AUC | 98.76% | 99.57% | 99.81% |

## 5.6 Final Test Results

```json
{
    "loss": 0.05478182473741351,
    "accuracy": 0.9975874547647768,
    "precision": 0.9302325581395349,
    "recall": 0.9523809523809523,
    "f1": 0.9411764705882353,
    "pr_auc": 0.99079969692722,
    "confusion_matrix": [
        [4055, 6],
        [4, 80]
    ]
}
```

### Metric Summary

| Metric | Result |
|---|---:|
| Test loss | 0.0547818 |
| Accuracy | 99.7587% |
| Spam precision | 93.0233% |
| Spam recall | 95.2381% |
| Spam F1-score | 94.1176% |
| PR-AUC | 99.0800% |

### Confusion Matrix

| Actual / Predicted | Not spam | Spam |
|---|---:|---:|
| Not spam | 4,055 | 6 |
| Spam | 4 | 80 |

### Interpretation

E2 detected 80 out of 84 spam comments.

Compared with E1:

- Three fewer spam comments were missed.
- Three additional legitimate comments were incorrectly flagged.
- Spam recall improved.
- Spam precision decreased.
- F1-score increased slightly.
- PR-AUC improved substantially.

This suggests that video-title context can provide useful information beyond the comment text alone.

However, the modest F1 improvement should not be overstated.

---

# 6. Experiment E3 — Dual-Input DistilBERT with Feature Fusion

## 6.1 Objective

E3 investigates whether processing video titles and comments independently before combining their representations is more effective than simple concatenation.

Unlike E2, E3 uses two separate forward passes through a shared DistilBERT encoder.

The title and comment therefore produce distinct contextual representations.

These representations are concatenated and passed through a classification head.

## 6.2 Architecture

The model uses one shared DistilBERT encoder.

The same encoder weights are used for both input branches.

This is important because the model does not contain two independently trained DistilBERT backbones.

Conceptually:

```text
             Video Title
                  |
                  v
             Tokenizer
                  |
                  v
        Shared DistilBERT Encoder
                  |
                  v
         Title CLS Embedding
             768 dimensions
                  |
                  |
                  +----------------+
                                   |
                                   v
                            Concatenation
                                   |
                                   v
                            1536 dimensions
                                   |
                                   v
                            Dropout (0.3)
                                   |
                                   v
                            Linear (1536, 512)
                                   |
                                   v
                                  ReLU
                                   |
                                   v
                            Dropout (0.2)
                                   |
                                   v
                            Linear (512, 2)
                                   |
                                   v
                             Classification
                                   ^
                                   |
             Comment               |
                |                  |
                v                  |
             Tokenizer             |
                |                  |
                v                  |
        Shared DistilBERT Encoder  |
                |                  |
                v                  |
        Comment CLS Embedding -----+
             768 dimensions
```

The architecture can be represented mathematically as:

\[
h_t = \operatorname{DistilBERT}(T)_{\mathrm{CLS}}
\]

\[
h_c = \operatorname{DistilBERT}(C)_{\mathrm{CLS}}
\]

\[
h = [h_t;h_c]
\]

\[
z = \operatorname{Classifier}(h)
\]

Where:

- \(T\) represents the video title.
- \(C\) represents the comment.
- \(h_t\) is the title representation.
- \(h_c\) is the comment representation.
- \(h\) is the concatenated feature vector.
- \(z\) contains the two classification logits.

The hidden size of the DistilBERT backbone is 768.

Therefore, feature concatenation produces a 1,536-dimensional vector.

## 6.3 Input Length Allocation

The token budget was divided between the two inputs.

| Input | Maximum tokens |
|---|---:|
| Video title | 48 |
| Comment | 80 |
| **Combined maximum** | **128** |

This keeps the combined maximum input-token budget comparable to E2's 128-token limit.

Note that E3 tokenizes the title and comment separately, so the actual special-token overhead and padding behaviour differ from E2.

## 6.4 Classification Head

The classification head uses:

| Layer | Configuration |
|---|---|
| Input | 1,536 dimensions |
| Dropout | 0.3 |
| Linear | 1,536 → 512 |
| Activation | ReLU |
| Dropout | 0.2 |
| Output linear layer | 512 → 2 |

## 6.5 Training Configuration

| Parameter | Value |
|---|---|
| Architecture | Shared dual-input DistilBERT |
| Backbone | DistilBERT multilingual |
| Title maximum length | 48 |
| Comment maximum length | 80 |
| Batch size | 16 |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Optimizer | AdamW |
| Loss | Class-weighted Cross Entropy |
| Gradient clipping | 1.0 |
| Mixed precision | Enabled |
| Validation checkpoint selection | Best validation F1 |

The same training CSV and test CSV used by E2 were used for E3.

The validation split used the same 90/10 stratified procedure and random seed.

## 6.6 Training Results

The full E3 training output was not retained in the experimental record for Epochs 1 and 2.

The recorded Epoch 3 results were:

Training loss:

```text
0.008979337733632842
```

Validation metrics:

```json
{
    "loss": 0.06007720911821819,
    "accuracy": 0.9983914209115281,
    "precision": 0.9726027397260274,
    "recall": 0.9466666666666667,
    "f1": 0.9594594594594594,
    "pr_auc": 0.9850233279561935,
    "confusion_matrix": [
        [3653, 2],
        [4, 71]
    ]
}
```

Epoch 3's F1-score was approximately 95.95%.

The best checkpoint was saved and subsequently loaded for test evaluation.

## 6.7 Final Test Results

```json
{
    "loss": 0.0317692486791588,
    "accuracy": 0.9983112183353438,
    "precision": 0.9529411764705882,
    "recall": 0.9642857142857143,
    "f1": 0.9585798816568047,
    "pr_auc": 0.9957993222704796,
    "confusion_matrix": [
        [4057, 4],
        [3, 81]
    ]
}
```

### Metric Summary

| Metric | Result |
|---|---:|
| Test loss | 0.0317692 |
| Accuracy | 99.8311% |
| Spam precision | 95.2941% |
| Spam recall | 96.4286% |
| Spam F1-score | 95.8580% |
| PR-AUC | 99.5799% |

### Confusion Matrix

| Actual / Predicted | Not spam | Spam |
|---|---:|---:|
| Not spam | 4,057 | 4 |
| Spam | 3 | 81 |

### Classification Report

```text
              precision    recall  f1-score   support

    Not spam       1.00      1.00      1.00      4061
        Spam       0.95      0.96      0.96        84

    accuracy                           1.00      4145
   macro avg       0.98      0.98      0.98      4145
weighted avg       1.00      1.00      1.00      4145
```

### Interpretation

E3 correctly identified 81 out of 84 spam comments.

It produced:

- 4 false positives.
- 3 false negatives.
- 95.29% spam precision.
- 96.43% spam recall.
- 95.86% spam F1-score.

It achieved the highest test accuracy, spam recall, F1-score, and PR-AUC among the three experiments.

The results suggest that independently extracting title and comment representations before feature fusion may provide a useful advantage.

---

# 7. Comparative Analysis of All Three Experiments

## 7.1 Verification of Common Test Set

Before comparing the models, the test CSV files were checked to ensure they contained identical comments.

The verification script normalized comment text using whitespace normalization and case folding.

The following comparisons were performed:

| Comparison | Common comments | Only in first | Only in second | Identical |
|---|---:|---:|---:|---|
| E1 vs E2 | 4,145 | 0 | 0 | Yes |
| E1 vs E3 | 4,145 | 0 | 0 | Yes |
| E2 vs E3 | 4,145 | 0 | 0 | Yes |

Label consistency was also checked:

| Comparison | Label conflicts |
|---|---:|
| E1 vs E2 | 0 |
| E1 vs E3 | 0 |
| E2 vs E3 | 0 |

**Conclusion:** All three models were evaluated on the exact same 4,145 normalized test comments, with consistent labels.

This is an important condition for a meaningful direct comparison.

## 7.2 Consolidated Test Metrics

| Metric | E1: Comment-only | E2: Concatenated | E3: Dual-input |
|---|---:|---:|---:|
| Test loss | Not retained | 0.0547818 | 0.0317692 |
| Accuracy | 99.7587% | 99.7587% | 99.8311% |
| Spam precision | **96.2500%** | 93.0233% | 95.2941% |
| Spam recall | 91.6667% | 95.2381% | **96.4286%** |
| Spam F1-score | 93.9024% | 94.1176% | **95.8580%** |
| PR-AUC | 95.5117% | 99.0800% | **99.5799%** |

## 7.3 Confusion Matrix Comparison

| Classification outcome | E1 | E2 | E3 |
|---|---:|---:|---:|
| True negatives | 4,058 | 4,055 | 4,057 |
| False positives | 3 | 6 | 4 |
| False negatives | 7 | 4 | 3 |
| True positives | 77 | 80 | 81 |
| Total | 4,145 | 4,145 | 4,145 |

## 7.4 Spam Detection Comparison

| Model | Spam detected | Spam missed |
|---|---:|---:|
| E1 | 77 / 84 | 7 |
| E2 | 80 / 84 | 4 |
| E3 | 81 / 84 | 3 |

E3 detected four more spam comments than E1 and one more than E2.

## 7.5 Performance Improvements

E2 compared with E1:

| Metric | Change |
|---|---:|
| Accuracy | 0.00 percentage points |
| Precision | -3.23 percentage points |
| Recall | +3.57 percentage points |
| F1-score | +0.21 percentage points |
| PR-AUC | +3.57 percentage points |

E3 compared with E1:

| Metric | Change |
|---|---:|
| Accuracy | +0.07 percentage points |
| Precision | -0.96 percentage points |
| Recall | +4.76 percentage points |
| F1-score | +1.95 percentage points |
| PR-AUC | +4.07 percentage points |

E3 compared with E2:

| Metric | Change |
|---|---:|
| Accuracy | +0.07 percentage points |
| Precision | +2.27 percentage points |
| Recall | +1.19 percentage points |
| F1-score | +1.74 percentage points |
| PR-AUC | +0.50 percentage points |

These are absolute percentage-point differences, not relative percentage improvements.

## 7.6 Interpretation of the Results

E1 achieves the highest spam precision.

This means that among the comments it flags as spam, it has the lowest proportion of false alarms.

E2 increases recall and PR-AUC compared with E1. It identifies more spam examples but also produces more false positives.

E3 achieves the strongest overall balance between spam precision and recall.

It achieves the highest F1-score and PR-AUC among the three experiments.

The results suggest that separate title and comment representation learning, followed by feature fusion, is a promising way to incorporate video context into spam classification.

However, the absolute F1 improvement over E1 is approximately 1.95 percentage points. It should not be described as an enormous performance improvement.

The PR-AUC improvement is more substantial and suggests improved ranking behaviour across classification thresholds.

---

# 8. Graphs and Visualizations to Include in the Final Report

The following graphs are recommended for the research report.

These are graph specifications based on the recorded results. The final report should generate the actual figures from the values below.

## 8.1 Model Performance Comparison

Grouped bar chart:

- X-axis: E1, E2, E3.
- Y-axis: Percentage.
- Series:
  - Accuracy
  - Spam precision
  - Spam recall
  - Spam F1-score

Values:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| E1 | 99.7587 | 96.2500 | 91.6667 | 93.9024 |
| E2 | 99.7587 | 93.0233 | 95.2381 | 94.1176 |
| E3 | 99.8311 | 95.2941 | 96.4286 | 95.8580 |

## 8.2 PR-AUC Comparison

Bar chart:

| Model | PR-AUC |
|---|---:|
| E1 | 95.5117% |
| E2 | 99.0800% |
| E3 | 99.5799% |

This graph is particularly important because PR-AUC is informative under class imbalance.

## 8.3 Confusion Matrix Heatmaps

Create three separate heatmaps:

E1:

```text
[[4058, 3],
 [7, 77]]
```

E2:

```text
[[4055, 6],
 [4, 80]]
```

E3:

```text
[[4057, 4],
 [3, 81]]
```

Use consistent colour scales and label axes clearly.

## 8.4 Spam Detection Comparison

Bar chart:

| Model | Detected spam | Missed spam |
|---|---:|---:|
| E1 | 77 | 7 |
| E2 | 80 | 4 |
| E3 | 81 | 3 |

## 8.5 E2 Training Progress

Line graphs across epochs:

Validation F1:

| Epoch | F1 |
|---|---:|
| 1 | 90.3614% |
| 2 | 96.5986% |
| 3 | 96.6443% |

Validation PR-AUC:

| Epoch | PR-AUC |
|---|---:|
| 1 | 98.7567% |
| 2 | 99.5706% |
| 3 | 99.8092% |

Training loss:

| Epoch | Training loss |
|---|---:|
| 1 | 0.1899101 |
| 2 | 0.0297144 |
| 3 | 0.0148013 |

Validation loss:

| Epoch | Validation loss |
|---|---:|
| 1 | 0.0187372 |
| 2 | 0.0491755 |
| 3 | 0.0248180 |

Do not invent E1 or E3 training curves from unavailable logs.

---

# 9. Threshold Analysis

Threshold analysis was initiated after E1 training.

The purpose is to investigate whether the default classification threshold of 0.5 is optimal for spam detection.

The threshold determines how large the predicted spam probability must be before a comment is classified as spam.

For example:

```python
prediction = 1 if spam_probability >= threshold else 0
```

Threshold selection should use validation predictions, not test predictions.

## 9.1 E1 Validation Threshold Results

The following values were obtained from E1 validation data:

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.10 | 86.67% | 86.67% | 86.67% |
| 0.15 | 87.84% | 86.67% | 87.25% |
| 0.20 | 89.04% | 86.67% | **87.84%** |
| 0.25 | 89.04% | 86.67% | **87.84%** |
| 0.30 | 89.04% | 86.67% | **87.84%** |
| 0.35 | 88.89% | 85.33% | 87.07% |
| 0.40 | 88.89% | 85.33% | 87.07% |
| 0.45 | 88.89% | 85.33% | 87.07% |
| 0.50 | 90.14% | 85.33% | 87.67% |
| 0.55 | 90.14% | 85.33% | 87.67% |
| 0.60 | 90.14% | 85.33% | 87.67% |
| 0.65 | 90.14% | 85.33% | 87.67% |
| 0.70 | 90.14% | 85.33% | 87.67% |
| 0.75 | 90.14% | 85.33% | 87.67% |
| 0.80 | 90.14% | 85.33% | 87.67% |
| 0.85 | 90.14% | 85.33% | 87.67% |
| 0.90 | 90.14% | 85.33% | 87.67% |

The best validation F1 was approximately 87.84%, achieved at thresholds 0.20, 0.25, and 0.30.

A provisional threshold of 0.30 was suggested when optimizing validation F1.

However, the improvement over 0.50 is very small.

## 9.2 E1 Validation Confusion Matrices

Threshold 0.10:

```text
[[3645, 10],
 [10, 65]]
```

Threshold 0.20–0.30:

```text
[[3647, 8],
 [10, 65]]
```

Threshold 0.35–0.45:

```text
[[3647, 8],
 [11, 64]]
```

Threshold 0.50–0.90:

```text
[[3648, 7],
 [11, 64]]
```

## 9.3 E1 Probability Distribution

The following probability distribution was collected from E1 validation predictions.

| Statistic | Not spam | Spam |
|---|---:|---:|
| Minimum | 1.94e-05 | 3.49e-05 |
| 25th percentile | 2.056e-05 | 0.9995 |
| Median | 2.12e-05 | 0.9995 |
| 75th percentile | 2.35e-05 | 0.9995 |
| Maximum | 0.9995 | 0.9995 |

The model produced very confident predictions for most examples.

There were also confidently incorrect predictions, which means threshold changes alone may not eliminate the model's classification errors.

No final threshold was frozen based on this analysis.

## 9.4 Pending Threshold Analysis

Equivalent threshold analysis is still required for E2 and E3.

Recommended outputs:

- Precision at each threshold.
- Recall at each threshold.
- F1-score at each threshold.
- Confusion matrix at each threshold.
- F1 versus threshold plot.
- Precision-recall curve.
- Validation probability distributions.

Thresholds should be selected independently for each architecture using validation data.

The final shared test set should only be evaluated after the threshold-selection process has been completed.

---

# 10. Model Loading Warnings

During E2 training, Hugging Face reported unexpected and missing weights when loading the pretrained model.

Examples included:

```text
vocab_transform.weight | UNEXPECTED
vocab_projector.bias   | UNEXPECTED
pre_classifier.weight | MISSING
classifier.weight     | MISSING
classifier.bias       | MISSING
```

These warnings are expected when loading a pretrained language-model checkpoint into a sequence-classification architecture.

The pretrained language-model prediction head is not needed for the binary classification task.

The task-specific classification layers are newly initialized and subsequently trained on the spam dataset.

These warnings do not by themselves indicate a failed model load.

---

# 11. Important Experimental Limitations

The following limitations must be acknowledged in any formal research report.

## 11.1 Dataset Imbalance

The shared test set contains only 84 spam examples out of 4,145 total examples.

This is approximately 2.03% positive examples.

Consequently, a small number of changed predictions can noticeably affect spam precision, recall, and F1-score.

Accuracy should not be treated as the primary performance metric.

## 11.2 Dataset Distribution

The test set was created using a stratified random split from the prepared dataset.

It represents held-out comments from the same overall dataset distribution.

It does not establish generalization to completely independent datasets, future YouTube comments, or entirely unseen channels.

## 11.3 Video and Author Metadata

The models do not receive video IDs, channel IDs, author IDs, or author metadata.

E2 and E3 receive only video titles and comments.

Therefore, the current results cannot establish whether author identity or channel-specific information would improve classification.

## 11.4 Potential Source-Dataset Bias

The original datasets were combined.

Their collection methods, spam definitions, annotation quality, and source distributions may differ.

This could affect model performance.

The original dataset provenance and annotation methodology should be documented in the final report if available.

## 11.5 Statistical Uncertainty

Only 84 positive test examples are available.

The differences between E1, E2, and E3 should therefore be interpreted cautiously.

A larger independent test set and confidence intervals would strengthen the conclusions.

## 11.6 Reproducibility

The experiments used a fixed random seed and consistent configuration.

However, exact library versions, hardware driver versions, CUDA version, full training logs, and saved checkpoints should be recorded for complete reproducibility.

---

# 12. Research Interpretation and Preliminary Conclusion

The three experiments provide an initial comparison of comment-only classification and two different methods of incorporating video context.

E1 establishes a strong baseline using comment text alone.

E2 demonstrates that concatenating the video title and comment can improve spam recall and PR-AUC, although its precision is lower than E1.

E3 uses separate title and comment representations with shared encoder weights and a feature-fusion classification head.

Among the three architectures, E3 achieved the highest test F1-score and PR-AUC.

The results are:

- E1 F1: 93.90%
- E2 F1: 94.12%
- E3 F1: 95.86%

The corresponding PR-AUC values are:

- E1: 95.51%
- E2: 99.08%
- E3: 99.58%

All three models were evaluated on the exact same 4,145 test comments, with zero overlap differences and zero label conflicts.

This provides a consistent basis for comparing their recorded test performance.

The preliminary evidence suggests that incorporating video-title context is beneficial and that dual-input feature fusion may provide a better representation strategy than simple concatenation.

However, further evaluation is needed before drawing broad conclusions about generalization or architectural superiority.

---

# 13. Planned Next Steps

The following tasks remain:

## 13.1 Complete Threshold Analysis

- Perform validation threshold analysis for E2.
- Perform validation threshold analysis for E3.
- Generate precision-recall curves.
- Generate F1-versus-threshold graphs.
- Select validation-based thresholds.
- Freeze the chosen thresholds before final test evaluation.

## 13.2 Common Test-Set Evaluation

All models already share the same test set.

After selecting validation thresholds, evaluate all three models on the same test examples using their respective frozen thresholds.

Produce a final comparison of:

- Default threshold results.
- Optimized threshold results.
- Precision.
- Recall.
- F1-score.
- PR-AUC.
- Confusion matrices.

Do not select thresholds using test performance.

## 13.3 External Generalization Evaluation

If possible, obtain an additional independent dataset.

Evaluate the trained models on data that was not involved in:

- Model training.
- Validation.
- Threshold selection.
- Architecture selection.

This would provide stronger evidence of real-world generalization.

## 13.4 Unseen-Author Evaluation

If author metadata is available in the original data, a separate exploratory experiment could investigate whether author-level information improves classification.

Such an experiment should use an appropriate group-based split to ensure that authors do not appear in both training and evaluation partitions.

This is a future experiment, not part of E1, E2, or E3.

## 13.5 Repeated Runs

Repeat the experiments with multiple random seeds and report mean and standard deviation.

This would help establish whether the observed architecture differences are consistent or caused partly by training randomness.

---

# 14. Recorded Project Structure

The local project was organized approximately as follows:

```text
dataset_for_skilllab/
│
├── .venv/
│
├── exp1/
│   ├── exp1.csv
│   ├── exp1_test.csv
│   ├── train.py
│   ├── split_data.py
│   └── results/
│       └── exp1_distilbert/
│
├── exp2/
│   ├── exp2.csv
│   ├── exp2_test.csv
│   ├── train.py
│   ├── split_data.py
│   └── results/
│       └── exp2_distilbert/
│           ├── config.json
│           ├── model.safetensors
│           ├── tokenizer.json
│           ├── tokenizer_config.json
│           └── metrics.json
│
├── exp3/
│   ├── exp3.csv
│   ├── exp3_test.csv
│   ├── train.py
│   └── results/
│       └── exp3_dual_distilbert/
│           ├── best_model.pt
│           └── metrics.json
│
└── temp.py
```

The structure above reflects the experiment files and outputs recorded during development. Verify actual filenames before using this tree as a final repository inventory.

---

# 15. Final Experimental Summary

| Property | E1 | E2 | E3 |
|---|---|---|---|
| Input | Comment | Title + comment | Separate title and comment |
| Backbone | DistilBERT multilingual | DistilBERT multilingual | Shared DistilBERT multilingual |
| Feature fusion | No | Implicit through sequence attention | Explicit concatenation |
| Maximum token budget | 128 | 128 | 48 + 80 |
| Epochs | 3 | 3 | 3 |
| Batch size | 16 | 16 | 16 |
| Learning rate | 2e-5 | 2e-5 | 2e-5 |
| Test examples | 4,145 | 4,145 | 4,145 |
| Spam examples | 84 | 84 | 84 |
| Accuracy | 99.7587% | 99.7587% | **99.8311%** |
| Precision | **96.2500%** | 93.0233% | 95.2941% |
| Recall | 91.6667% | 95.2381% | **96.4286%** |
| F1 | 93.9024% | 94.1176% | **95.8580%** |
| PR-AUC | 95.5117% | 99.0800% | **99.5799%** |

**Current best-performing architecture: E3 — Dual-input DistilBERT with feature fusion.**

This is the preliminary winner under the current shared test-set evaluation and default 0.5 decision threshold.

The conclusion should remain limited to the current dataset and experimental setup until threshold analysis, repeated runs, and external generalization testing are completed.

---

# 16. Instructions for Generating the Formal Research Report

Use this README as the source of truth.

Generate a comprehensive, technically detailed research report based on the recorded experiments.

The report should:

1. Explain the research motivation and objectives.
2. Describe both source datasets and the preparation process.
3. Explain the initial data leakage discovery and correction.
4. Describe the experimental methodology.
5. Explain DistilBERT and the three architectures.
6. Include detailed architecture diagrams.
7. Explain the shared encoder and feature-fusion mechanism in E3.
8. Include every recorded training and validation metric.
9. Include all final test metrics and confusion matrices.
10. Generate accurate comparative charts from the supplied numerical values.
11. Explain precision, recall, F1-score, accuracy, and PR-AUC in the context of class imbalance.
12. Discuss the observed differences between E1, E2, and E3.
13. Include the E1 threshold analysis.
14. Document the limitations and threats to validity.
15. Clearly distinguish observed results from hypotheses and interpretations.
16. Provide a scientifically cautious conclusion.
17. Include proposed future experiments.

Do not invent missing training logs, original dataset counts, package versions, statistical significance results, or external validation results.

Where information is unavailable, explicitly identify it as unavailable or pending.

Use formal academic language appropriate for a computer science research project.

The report should be detailed enough that another researcher can understand the experimental procedure and reproduce the work using the accompanying scripts and datasets.

Do not inflate the significance of small metric differences. Preserve all reported precision and numerical values accurately.

The central research question is:

**Does incorporating video-title context improve YouTube spam-comment classification, and does separate feature extraction with feature fusion outperform simple text concatenation?**