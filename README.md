# Airline Tweet Sentiment Analysis — Fine-Tuning DistilBERT

Fine-tuning **DistilBERT** to classify US-airline tweets into **negative / neutral / positive** sentiment. An end-to-end NLP project: data cleaning → tokenization → transfer learning → evaluation.

> **Course:** Machine Learning for Text Mining · **Team of 3**

---

## Results

| Metric | Score |
|---|---|
| **Accuracy** | **82%** |
| **Weighted F1** | **0.82** |
| Macro F1 | 0.78 |

**Per-class performance**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.92 | 0.86 | **0.89** | 1,835 |
| Neutral | 0.64 | 0.74 | 0.68 | 620 |
| Positive | 0.73 | 0.78 | 0.76 | 473 |

The model is strongest on negative tweets (the majority class) and, as expected, finds neutral tweets and sarcasm the hardest — both well-known challenges in sentiment analysis.

![Confusion Matrix](confusion_matrix.png)

---

## Overview

Airlines receive thousands of tweets daily. Manually tracking customer sentiment at that scale is impossible, so this project automates it. Instead of training a model from scratch, we **fine-tune a pretrained transformer (DistilBERT)** and adapt it to the airline-tweet domain — a practical demonstration of **transfer learning**.

## Dataset

- **Twitter US Airline Sentiment** (Kaggle) — ~14,640 labeled tweets toward six US airlines.
- Three classes: negative, neutral, positive — with a strong imbalance (~63% negative).
- Link: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

## Approach

1. **Preprocessing** — remove @mentions, URLs, special characters; strip whitespace; drop empty tweets; encode labels.
2. **Class imbalance** — handled with **class-weighted cross-entropy** so the model doesn't just predict "negative" for everything.
3. **Tokenization** — DistilBERT tokenizer (`distilbert-base-uncased`), max length 128, attention masks.
4. **Model** — `DistilBertForSequenceClassification` (~66M params, 3 output classes).
5. **Training** — AdamW (lr 2e-5), linear warm-up scheduler, 3 epochs, **early stopping**, best checkpoint saved.
6. **Reliability** — a 70% confidence threshold defaults uncertain predictions to neutral.
7. **Evaluation** — accuracy, precision/recall/F1, and a confusion matrix; plus custom hand-written test tweets.

## Tech Stack

`Python` · `PyTorch` · `Hugging Face Transformers` · `scikit-learn` · `pandas` · `NumPy` · `matplotlib`

## Repository Structure

```
.
├── Twitter_Sentiment_DistilBERT.ipynb     # main notebook (data → train → evaluate)
├── Report.docx                            # full project report
├── confusion_matrix.png                   # confusion-matrix evaluation plot
├── requirements.txt                       # Python dependencies
└── README.md                              # project overview (this file)
```

## How to Run

```bash
# 1. install dependencies
pip install torch transformers scikit-learn pandas numpy matplotlib

# 2. download the dataset from Kaggle (link above) into the project folder

# 3. open the notebook
jupyter notebook Twitter_Sentiment_DistilBERT.ipynb
```

## Key Takeaways

- Transfer learning lets a pretrained model reach strong performance with only a few thousand labeled examples.
- Class weighting meaningfully improves minority-class recall on imbalanced data.
- The hardest remaining cases are **sarcasm** ("Oh *great*, another delay!") and the ambiguous **neutral** class.

## Author

**Ahmed Samir Ali Kassem** — AI Engineering graduate
[LinkedIn](https://www.linkedin.com/in/ahmed-kassem-b42688243/) · [GitHub](https://github.com/Ahmedsamir739)
