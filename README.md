# COVID-19 Tweet Sentiment Analysis — RNN vs LSTM vs DistilBERT

Classify COVID-19 tweets as **Negative**, **Neutral** or **Positive**, compare three models, and deploy them with a Streamlit app.

## Dataset
[COVID-19 NLP Text Classification](https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification) (Kaggle).
Download `Corona_NLP_train.csv` and place it next to the notebook (loaded with `encoding="ISO-8859-1"`).
The 5 original classes are merged into 3.

## Models
| Model | Input |
|---|---|
| Simple RNN (baseline) | Cleaned text → Keras Tokenizer → padded sequences |
| LSTM | Cleaned text → Keras Tokenizer → padded sequences |
| DistilBERT (`distilbert-base-uncased`, fine-tuned) | Lightly cleaned text → BERT tokenizer |

## Results
| Model | Accuracy | Precision | Recall | F1 | Training Time |
|---|---|---|---|---|---|
| Simple RNN | 0.522 | 0.520 | 0.522 | 0.520 | 76 s |
| LSTM | 0.835 | 0.835 | 0.835 | 0.834 | 64 s |
| **DistilBERT** | **0.909** | **0.910** | **0.909** | **0.909** | 825 s (T4 GPU) |

Weighted averages on a stratified 20% test split (8,232 tweets).
**DistilBERT performed best**, then LSTM, while the Simple RNN was clearly the weakest (vanishing gradient).

## Project Structure
```
├── Sentiment_Analysis_LSTM_BERT.ipynb   # full pipeline: EDA, preprocessing, training, evaluation, saving
├── app.py                               # Streamlit app
├── requirements.txt
└── saved_models/
    ├── label_encoder.pkl
    ├── keras_tokenizer.pkl
    ├── sequence_config.json
    ├── rnn_model.keras
    ├── lstm_model.keras
    ├── evaluation_results.csv
    └── bert_sentiment_model/            # not in the repo (too large) — see below
```

## DistilBERT model
The fine-tuned DistilBERT model (~255 MB) is too large for GitHub.
Download it from: **[add your Google Drive / Hugging Face link here]** and extract it into `saved_models/bert_sentiment_model/`.

## Run
```bash
pip install -r requirements.txt
jupyter notebook Sentiment_Analysis_LSTM_BERT.ipynb   # train & save the models (GPU recommended)
streamlit run app.py
```

## Streamlit App
Enter a tweet, choose a model (LSTM / Simple RNN / DistilBERT), and get the predicted sentiment, confidence and class probabilities.

![App screenshot](screenshot.png)
