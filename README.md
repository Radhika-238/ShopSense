# ShopSense – Personalized E-Commerce Recommendation Platform

A hybrid product recommender built on the real **UCI Online Retail** dataset (UK online gift retailer, Dec 2010 – Dec 2011).

- **Hybrid engine:** collaborative filtering + content-based filtering + RFM customer-segment popularity, combined with a weighted score and an XGBoost reranker, with a popularity fallback for customers with little history.
- **Evaluation:** Precision@5/10 and NDCG@5/10 on chronological validation and test splits, compared against a popularity baseline.
- **Serving:** SQLite database → FastAPI backend → Streamlit dashboard (recommendations + customer analytics + model performance).

Tech stack: Python, Pandas, Scikit-learn, XGBoost, SQLite, FastAPI, Streamlit.

## Project structure

```
ShopSense/
├── model.py          # preprocessing, segmentation, recommenders, XGBoost, evaluation, database creation
├── api.py            # FastAPI endpoints (read saved results from SQLite / results folder)
├── app.py            # Streamlit dashboard (calls the API with requests)
├── requirements.txt
├── data/             # put "Online Retail.xlsx" here; shopsense.db is generated here
└── results/          # metrics.csv and summary.json are generated here
```

## Setup (macOS)

```bash
cd ShopSense
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
brew install libomp          # XGBoost needs the OpenMP runtime on macOS (skip if already installed)
```

## Dataset

UCI Online Retail (CC BY 4.0): https://archive.ics.uci.edu/dataset/352/online+retail

Download via the page's **Download** button, or from the terminal:

```bash
curl -L -o data/online_retail.zip "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
unzip -o data/online_retail.zip -d data
```

You must end up with this exact file: `data/Online Retail.xlsx` (541,909 rows).

## Run

```bash
python model.py                  # ~ a few minutes; prints all metrics, builds the DB, saves results/
uvicorn api:app --reload         # terminal 2 (keep the venv activated)
streamlit run app.py             # terminal 3 (keep the venv activated)
```

API docs: http://127.0.0.1:8000/docs  ·  Dashboard: http://localhost:8501

## How it works

1. **Preprocessing** – drop missing CustomerID/Description and duplicates, remove cancelled invoices (`C…`), non-positive quantity/price and non-product codes (POST, M, DOT…), compute `Revenue = Quantity × UnitPrice`.
2. **Segmentation** – per customer: Recency, Frequency, Monetary → log transform → `StandardScaler` → K-Means for k = 3…5, keeping the k with the best Silhouette Score. Clusters are named (Champions, Loyal, Regular, At Risk, Dormant) by ranking their average RFM.
3. **Collaborative filtering** – sparse customer × product matrix; 30 nearest customers by cosine similarity (`NearestNeighbors`, no dense similarity matrix); products scored by similarity-weighted neighbour purchases.
4. **Content-based filtering** – TF-IDF on product descriptions; a customer profile is the sum of the TF-IDF vectors of bought products; products ranked by cosine similarity to the profile.
5. **Weighted hybrid** – each component is scaled to 0–1 per customer, then `0.4·CF + 0.3·content + 0.3·segment popularity`. Customers with fewer than 3 distinct products get overall popularity instead.
6. **XGBoost reranker** – takes the top 50 hybrid candidates per customer; features = CF, content, segment-popularity, popularity and hybrid scores; label = bought in the following period; negatives are sampled (5 per positive). It reorders the 50 candidates by predicted purchase probability.
7. **Evaluation** – models are scored only on **new** products (items the customer had not bought before the period), so repeat purchases don't inflate results.

### Chronological splits (no leakage)

| Split | Period | Models built from |
|---|---|---|
| Train | before 2011-09-01 | – |
| Validation | 2011-09-01 → 2011-11-01 | purchases before 2011-09-01 (segments, similarities, TF-IDF, popularity all recomputed from this history only); XGBoost trained on the 2011-06-01 → 2011-09-01 window using history before 2011-06-01 |
| Test | 2011-11-01 → end | purchases before 2011-11-01; XGBoost retrained on the validation window |

The weighted hybrid and XGBoost-reranked hybrid are compared on **validation NDCG@10**; the winner is then reported on the test split. Up to 1,000 customers per split are evaluated using a fixed random seed; the exact sample sizes are printed and saved.

The final database uses all data as history and the selected model to generate top-10 recommendations for every customer.

## Outputs

- `results/metrics.csv` – Precision@5/10 and NDCG@5/10 for all 5 models on validation and test.
- `results/summary.json` – dataset sizes, segments, Silhouette Score, selected model, % improvement over popularity, sample sizes.
- `data/shopsense.db` – tables: `customers` (with RFM + segment), `products`, `transactions`, `recommendations`.

Your resume numbers come from `results/summary.json` and `results/metrics.csv` after you run the pipeline.

## API endpoints

| Endpoint | Returns |
|---|---|
| `GET /customers` | all customer IDs with segment |
| `GET /recommendations/{customer_id}` | segment, RFM, purchase history, top-10 recommendations with scores |
| `GET /analytics` | totals, top products, segment sizes and RFM averages |
| `GET /metrics` | evaluation table + summary |

## Notes and limitations

- Metrics for "discover new products" recommendation on retail data are naturally small in absolute terms; compare models by relative improvement.
- Fixed hybrid weights and a single XGBoost configuration are intentional (no tuning, to keep the project explainable).
- Dataset credit: Chen, D. (2015). Online Retail. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33
