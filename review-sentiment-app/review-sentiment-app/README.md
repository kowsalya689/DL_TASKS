# Movie Review Sentiment Analyzer (web app)

A natural language processing web app. Paste a movie review and it says whether the review is **positive** or **negative**, and **highlights the words that drove the decision** (green pushes towards positive, red towards negative). Seeing why a model decided something is the point of this project.

**Model:** TF-IDF word and word-pair features + logistic regression (scikit-learn)
**Data:** 2,000 movie reviews (1,000 positive and 1,000 negative), the classic Pang and Lee dataset
**Test accuracy:** 87.3% on 400 held-back reviews

| Model | Cross-validation accuracy | Test accuracy |
|-------|---------------------------|---------------|
| Always predict one class (baseline) | 0.500 | 0.500 |
| Naive Bayes (word counts) | 0.825 | 0.815 |
| **Logistic regression (TF-IDF, used)** | **0.875** | **0.873** |

Precision and recall are both about 0.87 for each class. With only 400 test reviews, treat the 87.3% as roughly **87% give or take 3 points**. Results can differ slightly between library versions. Run `python train.py` to print everything, including the words below.

## What the model learned
The words that push most strongly towards **negative**: *bad, worst, boring, nothing, supposed, the worst*
The words that push most strongly towards **positive**: *great, the best, perfect, excellent, hilarious*

Some strong words are quirks of this dataset and not sentiment. For example *script* and *plot* push towards negative, because reviewers mostly mention them when criticising, and *also* and *very* push towards positive. This is a good example of why it helps to look inside a model.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the reviews (about 4 MB) and trains the model, which takes a few seconds.

## Files
- `train.py` loads the reviews, compares three models, and saves the best to `model.joblib`
- `app.py` is the Streamlit web page, including the word highlighting
- `requirements.txt` lists the libraries

## How the highlighting works
Logistic regression gives every word a weight. For a review, each word's push is *its weight x how important it is in this review (its TF-IDF score)*. The app colours each word by that number. The user's text is escaped before it is shown, so pasted HTML cannot run.

## Limitations
- Only 2,000 reviews, so the model knows few words. A larger dataset or a pre-trained language model would do much better.
- The reviews are long (about 640 words on average). Short texts such as tweets, or texts about other topics such as restaurants or products, are less reliable.
- It counts words and does not understand sentences. "Not good" is handled only because the word pair "not good" happens to appear in the training data. Sarcasm is not understood at all.
- Mixed reviews get a single label. The highlighting shows both sides, but the verdict is just which side is heavier.
- The highlights show what the model relies on. That is not the same as the right reason, as the *script* and *plot* quirks show.

## Ideas to improve
- Train on the larger IMDB 50,000-review dataset and compare
- Replace the model with a transformer such as DistilBERT (the first major step up) and compare accuracy and speed
- Add a neutral class for mixed reviews
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)
