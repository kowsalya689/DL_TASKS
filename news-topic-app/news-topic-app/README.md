# News Topic Classifier (web app)

A small machine learning web app. Paste a news headline or article and it predicts the topic: **World, Sports, Business** or **Sci/Tech**. A bar chart shows how confident the model is for each topic.

**Model:** TF-IDF word and word-pair features + logistic regression (scikit-learn)
**Data:** AG News (120,000 training articles, 7,600 test articles)
**Test result:** 92% accuracy

| Topic | Precision | Recall |
|-------|-----------|--------|
| World | 0.93 | 0.92 |
| Sports | 0.96 | 0.98 |
| Business | 0.89 | 0.89 |
| Sci/Tech | 0.90 | 0.91 |

Results can differ slightly between library versions.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the data (about 30 MB) and trains the model, which takes about a minute. You can also train it yourself:

```bash
python train.py
```

## Files
- `train.py` loads the data, trains and evaluates the model, and saves `model.joblib`
- `app.py` is the Streamlit web page
- `requirements.txt` lists the libraries

## Limitations
- Only 4 broad topics; text about something else (for example health) is forced into one of them.
- Business and Sci/Tech are the most often confused, as many technology stories are also about companies.
- English text only, from one news collection.

## Ideas to improve
- Compare with a neural network or a transformer
- Show the words that pushed the prediction towards a topic
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)
