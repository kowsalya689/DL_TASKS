# Customer Segmentation (web app)

A small unsupervised machine learning web app. K-means clustering groups 200 mall customers by **annual income** and **spending score**. Enter a new customer with the sliders and the app shows which group they belong to, on a chart with all the other customers.

**Model:** K-means clustering (scikit-learn), 5 groups
**Data:** Mall Customers dataset (200 customers: age, gender, income, spending score)

## Choosing 5 groups
The training script tries 2 to 8 groups and prints a silhouette score (how well separated the groups are). 5 groups scored best:

| Groups (k) | 2 | 3 | 4 | **5** | 6 | 7 | 8 |
|------------|---|---|---|-------|---|---|---|
| Silhouette | 0.297 | 0.468 | 0.493 | **0.554** | 0.540 | 0.529 | 0.455 |

## The five groups

| Group | Customers | Avg income (k$) | Avg spending score | Avg age |
|-------|-----------|-----------------|--------------------|---------|
| Average customers | 81 | 55.3 | 49.5 | 42.7 |
| Big spenders | 39 | 86.5 | 82.1 | 32.7 |
| Careful high earners | 35 | 88.2 | 17.1 | 41.1 |
| Budget savers | 23 | 26.3 | 20.9 | 45.2 |
| Spenders on a budget | 22 | 25.7 | 79.4 | 25.3 |

The names are chosen automatically from each group's income and spending. Results can differ slightly between library versions.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the data and trains the model (a few seconds). You can also run `python train.py`.

## Files
- `train.py` loads the data, chooses and fits the clustering, prints a summary, and saves `model.joblib`
- `app.py` is the Streamlit web page
- `requirements.txt` lists the libraries

## Limitations
- Only 200 customers, so the groups are a rough picture.
- Clustering finds groups but does not explain why they exist. The group names are our own interpretation.
- Age and gender are not used to form the groups.

## Ideas to improve
- Include age in the clustering and compare the groups
- Try other methods such as DBSCAN or hierarchical clustering
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)
