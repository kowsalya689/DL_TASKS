# NLP Mini Projects, Part 3: Keywords, Search and Summaries

Three beginner notebooks that work with text **without any neural network**. Each one is run end to end, and the outputs are saved so you can read the results on GitHub.

| # | Notebook | What it does | Main result |
|---|----------|--------------|-------------|
| 1 | `01_keyword_extraction.ipynb` | Picks the 5 most important words of a news article with TF-IDF | 5 keywords guess the topic 80.5% of the time (random words: 75.4%, whole article: 86.8%) |
| 2 | `02_related_article_search.ipynb` | Finds the most similar articles (TF-IDF vs LSA) | 83.4% of the top 5 results are in the right category (random: 25.1%); LSA 81.0% |
| 3 | `03_text_summarizer.ipynb` | Summarizes a movie review in 3 sentences with TextRank | The summary keeps the verdict 71.6% of the time, the same as 3 random sentences (71.2%); the full review gives 87.8% |

## Honest findings
- **Keywords:** TF-IDF is better than random words, but only by a few points. In short news text it mostly favours rare words.
- **Search:** it works well without ever seeing the categories. LSA was *not* better than plain TF-IDF here. About 4% of test articles have a near-copy in the index.
- **Summarizer:** TextRank is no better than random sentences at keeping a reviewer's opinion, because it picks the sentences that retell the plot. It suits news better than reviews.

Scores are uncertain by about 1 to 2 points, so small gaps are not proof.

## Data (downloaded automatically)
- AG News, 4 categories of news articles (notebooks 1 and 2)
- Movie review polarity dataset, 2,000 reviews (notebook 3)

## How to run
```bash
pip install -r requirements.txt
jupyter notebook
```
Open a notebook and choose **Run all**. It needs an internet connection to download the data. Each notebook takes under a minute on a normal laptop.

## Ideas to extend
- Keywords: use word pairs (`ngram_range=(1, 2)`).
- Search: add a search box with `input()` or a small Streamlit page.
- Summarizer: try summarizing news instead of reviews and compare.
