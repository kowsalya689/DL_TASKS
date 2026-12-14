# NLP Mini Projects

Three beginner-friendly text classification projects built with TensorFlow / Keras.

| # | Project | Data | Test accuracy |
|---|---------|------|---------------|
| 1 | [Spam message detection](01_spam_message_detection.ipynb) | SMS Spam Collection, spam / ham | 97.0% |
| 2 | [Tweet sentiment analysis](02_tweet_sentiment_analysis.ipynb) | NLTK Twitter samples, positive / negative | 74.8% |
| 3 | [News topic classification](03_news_topic_classification.ipynb) | AG News, 4 topics | 91.6% |

Accuracy can differ slightly between machines and library versions.

## Model
Text -> TextVectorization -> Embedding -> Average pooling -> Dense layers -> Prediction

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

Or upload a notebook to [Google Colab](https://colab.research.google.com) and choose **Runtime > Run all**.
An internet connection is needed to download the data.
