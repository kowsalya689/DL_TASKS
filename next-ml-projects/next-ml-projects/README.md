# Machine Learning Mini Projects

| # | Project | Model | Data | Result on test data |
|---|---------|-------|------|---------------------|
| 1 | [Fake news detection](01_fake_news_detection.ipynb) | Bidirectional LSTM | Real / fake news articles | 91.6% accuracy |
| 2 | [Emotion detection](02_emotion_detection.ipynb) | Bidirectional LSTM | GoEmotions, 7 classes | 58.8% accuracy, 0.51 macro F1 |
| 3 | [House price prediction](03_house_price_prediction.ipynb) | Dense neural network | California housing, 1990 | Average error $36,328, R2 0.778 |

Results can differ slightly between machines and library versions.

## Limitations
- Fake news: learns the writing style of one dataset; it does not check facts.
- Emotion: rare emotions are hard, and the data contains strong language.
- House prices: old data with capped values, not suitable for current prices.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

Or upload a notebook to [Google Colab](https://colab.research.google.com) and choose **Runtime > Run all**.
An internet connection is needed to download the data.
