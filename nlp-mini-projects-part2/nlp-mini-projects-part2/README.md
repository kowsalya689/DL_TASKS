# NLP Mini Projects, Part 2

Three more beginner-friendly natural language processing projects. Unlike Part 1 (which classified text), these explore **unlabelled text**: finding topics, fixing spelling, and predicting words. They use only `scikit-learn`, `pandas` and `matplotlib` (no deep learning libraries), and each notebook runs from top to bottom in under a minute.

| # | Project | Idea | Data | Headline result |
|---|---------|------|------|-----------------|
| 1 | [Topic discovery](01_topic_discovery.ipynb) | NMF topic modelling on TF-IDF | 20,000 AG News articles | 8 clear topics found without labels; 73.9% match the real categories |
| 2 | [Spelling corrector](02_spelling_corrector.ipynb) | Edit distance plus word frequency | News text (3.8 million words) | Fixes 90.0% of one-letter typos, 68.2% of two-letter typos |
| 3 | [Next-word prediction](03_next_word_prediction.ipynb) | n-gram language model | Shakespeare (250,000 words) | Right word in the top 3 suggestions 24.4% of the time |

## What each notebook teaches

**1. Topic discovery.** Cleaning the text matters. The first attempt gave topics full of web-page junk (`lt gt fullquote http href`). After cleaning, the topics are clear: oil prices, Iraq, sport, company earnings, US politics, a software takeover bid, Microsoft/Google/software, and general company deals. To check them, they are compared with the real categories, which the model never saw. 69.0% of articles match with 4 topics, 73.9% with 8, and 73.6% with 12. Purity is a rough check, not a score to maximise.

**2. Spelling corrector.** Tested on 1,857 one-letter and 569 two-letter typos made by damaging real words from articles that were *not* used for learning.

| | One letter wrong | Two letters wrong |
|---|---|---|
| Choose the most common candidate word | **90.0%** | **68.2%** |
| Choose alphabetically (no frequency) | 72.1% | 47.6% |

Word frequency is worth about 20 points. Dropping words seen fewer than 3 times (typos inside the news text itself, such as *goverment*) removed 44% of the different words but under 1% of the text, and made the corrector work properly.

**3. Next-word prediction.** Tested on the last 10% of the plays, which the model never saw.

| Model | Top-1 | Top-3 |
|---|---|---|
| Always suggest the most common words | 8.3% | 16.9% |
| Bigram (last word) | 13.6% | 24.4% |
| Trigram with backoff (last two words) | 13.6% | 22.9% |

A surprise: the trigram is no better than the bigram. It only wins when the last two words were seen 10 or more times in training (26% against 24%). When they were seen only once or twice it is much worse (12% against 23%), because a couple of examples are a noisy guide. More context needs much more text.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

Or upload a notebook to [Google Colab](https://colab.research.google.com) and choose **Runtime > Run all**. An internet connection is needed to download the data (about 30 MB for AG News in projects 1 and 2, and 1 MB for Shakespeare in project 3).

## How I checked these
- Every notebook was run from top to bottom without errors, and the outputs and charts are saved in the files.
- I ran them again from scratch on a clean copy and the printed results were identical (the notebooks fix their random seeds). On my test machine they took 8, 32 and 12 seconds.
- The README numbers were checked against the notebook outputs.

## Limitations
- **Topic discovery:** the number of topics is a choice, and the biggest topic (general company news) is vague.
- **Spelling corrector:** the typos are random, while human typos follow patterns, so real accuracy would differ. It only fixes words that are not real words, so *too* for *to* is missed, and it can pick the wrong real word: *planat* became *plant* and not *planet*, because *plant* is more common. Its vocabulary is news from 2004-2005.
- **Next-word prediction:** one author and one small text. The generated text sounds like Shakespeare but has no meaning.

## Ideas to improve
- Topic discovery: try LDA instead of NMF, and compare
- Spelling corrector: use the words around the typo to choose between candidates
- Next-word prediction: add smoothing, or compare with a small neural network (an LSTM)
- Turn any of them into a small web app, like in the earlier projects
