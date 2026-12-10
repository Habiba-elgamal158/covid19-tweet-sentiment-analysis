# COVID-19 Tweet Sentiment Analysis — RNN vs LSTM vs DistilBERT

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://covid19-tweet-sentiment-analysis-p3vpcygw58unl7zhlfdt9s.streamlit.app/)

Classify COVID-19 tweets as **Negative**, **Neutral** or **Positive**, compare three models, and deploy them with a Streamlit app.

🔗 **Live demo:** https://covid19-tweet-sentiment-analysis-p3vpcygw58unl7zhlfdt9s.streamlit.app/

---

## Dataset

[COVID-19 NLP Text Classification](https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification) (Kaggle).
The notebook downloads it automatically with `kagglehub` and loads `Corona_NLP_train.csv` with `encoding="ISO-8859-1"`.

The 5 original classes are merged into 3:

| New class | Original classes |
|---|---|
| Negative | Extremely Negative + Negative |
| Neutral | Neutral |
| Positive | Positive + Extremely Positive |

Class distribution after merging: Positive 43.8%, Negative 37.4%, Neutral 18.7% (the dataset is moderately imbalanced; Neutral is the minority class).

---

## Models

| Model | Input |
|---|---|
| Simple RNN (baseline) | Cleaned text → Keras Tokenizer → padded sequences |
| LSTM | Cleaned text → Keras Tokenizer → padded sequences |
| DistilBERT (`distilbert-base-uncased`, fine-tuned) | Lightly cleaned text → DistilBERT tokenizer |

**Preprocessing (RNN/LSTM):** lowercase, remove URLs / HTML / mentions, emojis to text, expand contractions, remove `#` (keep the word), remove numbers and punctuation, tokenize, remove stopwords (keeping *not, no, nor, never*), lemmatize.

---

## Results

| Model | Accuracy | Precision | Recall | F1 | Training Time |
|---|---|---|---|---|---|
| Simple RNN | 0.522 | 0.520 | 0.522 | 0.520 | 76 s |
| LSTM | 0.835 | 0.835 | 0.835 | 0.834 | 64 s |
| DistilBERT | 0.909 | 0.910 | 0.909 | 0.909 | 825 s (T4 GPU) |

Weighted averages on a stratified 20% test split (8,232 tweets).

**F1-score per class:**

| Model | Negative | Neutral | Positive |
|---|---|---|---|
| Simple RNN | 0.43 | 0.59 | 0.56 |
| LSTM | 0.85 | 0.77 | 0.85 |
| DistilBERT | 0.92 | 0.87 | 0.92 |

The full results table is in [`results/evaluation_results.csv`](results/evaluation_results.csv).

### Confusion Matrices

| Simple RNN | LSTM | DistilBERT |
|---|---|---|
| ![RNN](images/rnn_confusion_matrix.png) | ![LSTM](images/lstm_confusion_matrix.png) | ![DistilBERT](images/bert_confusion_matrix.png) |

### Training Curves

| Model | Accuracy | Loss |
|---|---|---|
| Simple RNN | ![RNN accuracy](images/rnn_accuracy.png) | ![RNN loss](images/rnn_loss.png) |
| LSTM | ![LSTM accuracy](images/lstm_accuracy.png) | ![LSTM loss](images/lstm_loss.png) |

---

## Conclusion

- **Best model:** DistilBERT (accuracy 0.909, F1 0.909), followed by LSTM (0.835) and Simple RNN (0.522).
- **Why DistilBERT is best:** it is pre-trained on large text corpora, uses self-attention to look at all words at once, and builds context-aware representations, so it handles negation and word order better than a model trained from scratch on ~33k tweets.
- **Why Simple RNN is weakest:** it struggles to carry information across many time steps (vanishing gradient). Padding the sequences at the end without masking may also make this worse, since the RNN processes many padding tokens after the real words.
- **Why LSTM beats Simple RNN:** its gates control what to keep or forget, so it remembers important words for longer.
- **Trade-off:** DistilBERT needs a GPU and ~13 minutes to train, while LSTM trains in about one minute with a much smaller model.

---

## Limitations

- The dataset is from 2020 and focused on COVID-19, so the models may not generalize to other topics or time periods.
- The 5 original classes were merged into 3, which loses the "extreme" sentiment information.
- Models can fail on sarcasm, negation in unusual phrasing, and informal or non-English text.
- Results come from a single train/test split and a single run (seed 42).

---

## Project Structure

```
├── Sentiment_Analysis_LSTM_BERT.ipynb   # full pipeline: EDA, preprocessing, training, evaluation, saving
├── app.py                               # Streamlit app
├── requirements.txt                     # dependencies
├── keras_tokenizer.pkl                  # saved Keras tokenizer
├── label_encoder.pkl                    # saved LabelEncoder
├── sequence_config.json                 # max_len and padding settings
├── lstm_model.keras                     # trained LSTM
├── rnn_model.keras                      # trained Simple RNN
├── images/                              # confusion matrices and training curves
└── results/
    └── evaluation_results.csv           # model comparison table
```

---

## DistilBERT Model

The fine-tuned DistilBERT model (~268 MB) is too large for GitHub, so the live app runs the LSTM and Simple RNN models.

 **Download the full saved models archive (including DistilBERT):**
[Google Drive](https://drive.google.com/file/d/1oJJWtxqozgo87XsakVQLgFfFfOQLrgza/view?usp=sharing)

After extracting the archive, copy the `saved_models/bert_sentiment_model/` folder next to `app.py`. The app adds DistilBERT to the dropdown automatically.

---

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain the models, also install:

```bash
pip install kagglehub datasets matplotlib
```

The notebook was run on Google Colab with a T4 GPU.

---

## Streamlit App

Enter a tweet, choose a model, and click **Predict** to get the predicted sentiment, the confidence score and the probability of each class. The app also shows the evaluation results table of all three models.

### Prediction

![App prediction](images/app_screenshot.png)

### Class probabilities and model evaluation results

![Class probabilities and evaluation table](images/app_probabilities.png)
