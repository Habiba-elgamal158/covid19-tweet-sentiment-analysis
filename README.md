# COVID-19 Tweet Sentiment Analysis — RNN vs LSTM vs DistilBERT

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://covid19-tweet-sentiment-analysis-p3vpcygw58unl7zhlfdt9s.streamlit.app/)

Classify COVID-19 tweets as **Negative**, **Neutral** or **Positive**, compare three models, and deploy them with a Streamlit app.

🔗 **Live demo:** https://covid19-tweet-sentiment-analysis-p3vpcygw58unl7zhlfdt9s.streamlit.app/

## Dataset
[COVID-19 NLP Text Classification](https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification) (Kaggle).
The notebook downloads it automatically with `kagglehub` and loads `Corona_NLP_train.csv` with `encoding="ISO-8859-1"`.
The 5 original classes are merged into 3: Negative (Extremely Negative + Negative), Neutral, Positive (Positive + Extremely Positive).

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
Confusion matrices and training curves are in the notebook.

## Project Structure
```
├── Sentiment_Analysis_LSTM_BERT.ipynb   # full pipeline: EDA, preprocessing, training, evaluation, saving
├── app.py                               # Streamlit app
├── requirements.txt                     # dependencies for the deployed app
├── keras_tokenizer.pkl                  # saved Keras tokenizer
├── label_encoder.pkl                    # saved LabelEncoder
├── sequence_config.json                 # max_len and padding settings
├── lstm_model.keras                     # trained LSTM
└── rnn_model.keras                      # trained Simple RNN
```

## DistilBERT model
The fine-tuned DistilBERT model (~268 MB) is too large for GitHub, so the live app runs the **LSTM** and **Simple RNN** models.
Download the full saved models archive (including DistilBERT) from: **[add your Google Drive link here]**.
To use DistilBERT in the app locally, extract `bert_sentiment_model/` next to `app.py` — the app adds it to the dropdown automatically.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
`requirements.txt` is the lightweight version used for the Streamlit Cloud deployment (LSTM / RNN only).
To train the models or run DistilBERT, also install: `transformers torch datasets matplotlib`
(the notebook was run on Google Colab with a T4 GPU).

## Streamlit App
Enter a tweet, choose a model, and click **Predict** to get the predicted sentiment, the confidence score and the probability of each class.
