"""
ShopSense - model.py
Pipeline: clean data -> RFM segmentation -> collaborative + content-based filtering
          -> weighted hybrid -> XGBoost reranker -> chronological evaluation -> SQLite.
Run once with:  python model.py
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ============================================================ 0. SETTINGS
BASE = Path(__file__).parent
DATA_FILE = BASE / "data" / "Online Retail.xlsx"
DB_FILE = BASE / "data" / "shopsense.db"
RESULTS = BASE / "results"

SEED = 42
# Chronological split (data covers 2010-12-01 .. 2011-12-09):
#   train      : before VAL_START
#   validation : VAL_START .. TEST_START
#   test       : TEST_START .. end of data
# XGB_START..VAL_START is the "future" window used only to train the reranker for validation.
XGB_START = pd.Timestamp("2011-06-01")
VAL_START = pd.Timestamp("2011-09-01")
TEST_START = pd.Timestamp("2011-11-01")

N_NEIGHBORS = 30                  # similar customers used by collaborative filtering
MIN_HISTORY = 3                   # customers with fewer distinct products get the popularity fallback
WEIGHTS = {"cf": 0.4, "cb": 0.3, "seg": 0.3}  # simple weighted hybrid (sums to 1)
POOL_SIZE = 50                    # top hybrid candidates that XGBoost reranks
NEG_RATIO = 5                     # sampled negatives per positive when training XGBoost
N_EVAL = 1000                     # max customers evaluated per split (reproducible sample)
N_XGB_CUSTOMERS = 2000            # max customers used to train XGBoost
TOP_N = 10                        # recommendations stored per customer

POP, CF, CB, HYB, XGB = ("Popularity baseline", "Collaborative filtering", "Content-based filtering",
                         "Weighted hybrid", "XGBoost reranked hybrid")
FEATURES = ["cf", "cb", "seg", "pop", "hybrid"]  # XGBoost input features


# ============================================================ 1. PREPROCESSING
def load_and_clean():
    """Read the UCI Online Retail file and return (clean dataframe, original row count)."""
    raw = pd.read_excel(DATA_FILE, dtype={"InvoiceNo": str, "StockCode": str})
    df = raw.dropna(subset=["CustomerID", "Description"]).drop_duplicates()   # missing values + duplicates
    df = df[~df["InvoiceNo"].str.startswith("C")]                              # cancelled invoices
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]                      # invalid quantity / price
    df["StockCode"] = df["StockCode"].str.upper()
    df = df[df["StockCode"].str.match(r"^\d{5}")]                              # real products (drops POST, DOT, M, ...)
    df["Description"] = df["Description"].str.strip().str.upper()
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]                           # transaction revenue
    return df.reset_index(drop=True), len(raw)


def build_product_table(df):
    """One row per product: most common description and median price."""
    return df.groupby("StockCode").agg(Description=("Description", lambda s: s.mode()[0]),
                                       UnitPrice=("UnitPrice", "median"))


# ============================================================ 2. CUSTOMER SEGMENTATION (RFM + K-Means)
def segment_customers(history):
    """RFM features -> StandardScaler -> K-Means. Uses ONLY the given history."""
    as_of = history["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = history.groupby("CustomerID").agg(Last=("InvoiceDate", "max"),
                                            Frequency=("InvoiceNo", "nunique"),
                                            Monetary=("Revenue", "sum"))
    rfm["Recency"] = (as_of - rfm.pop("Last")).dt.days
    rfm = rfm[["Recency", "Frequency", "Monetary"]]

    # log transform reduces the heavy skew of spending data, then standardize
    X = StandardScaler().fit_transform(np.log1p(rfm))

    # simple cluster selection: try k = 3..5 and keep the best Silhouette Score
    best_score, best_labels, best_k = -1, None, None
    for k in range(3, 6):
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X)
        score = silhouette_score(X, labels)
        if score > best_score:
            best_score, best_labels, best_k = score, labels, k

    # name clusters by quality: high frequency + high spend + low recency (days since last order) = best
    centers = pd.DataFrame(X, columns=["R", "F", "M"]).groupby(best_labels).mean()
    order = (centers["F"] + centers["M"] - centers["R"]).sort_values().index.tolist()
    middle = {3: ["Regular"], 4: ["At Risk", "Loyal"], 5: ["At Risk", "Regular", "Loyal"]}[best_k]
    names = ["Dormant"] + middle + ["Champions"]
    rfm["Segment"] = pd.Series(best_labels, index=rfm.index).map(dict(zip(order, names)))
    return rfm, best_score


# ============================================================ 3. RECOMMENDATION BUILDING BLOCKS
def build_context(history, products):
    """Everything the recommenders need, computed from `history` only (no future data)."""
    rfm, silhouette = segment_customers(history)
    customers = rfm.index.to_numpy()
    items = np.sort(history["StockCode"].unique())
    cust_idx = pd.Series(np.arange(len(customers)), index=customers)
    item_idx = pd.Series(np.arange(len(items)), index=items)

    # sparse customer x product matrix (1 = customer bought the product)
    pairs = history[["CustomerID", "StockCode"]].drop_duplicates()
    U = csr_matrix((np.ones(len(pairs)), (cust_idx.loc[pairs["CustomerID"]].values,
                                          item_idx.loc[pairs["StockCode"]].values)),
                   shape=(len(customers), len(items)))

    # collaborative filtering: nearest neighbours by cosine distance on the sparse matrix
    nn = NearestNeighbors(n_neighbors=N_NEIGHBORS + 1, metric="cosine", algorithm="brute").fit(U)

    # content-based: TF-IDF of product descriptions
    tfidf = TfidfVectorizer(stop_words="english").fit_transform(products.loc[items, "Description"])

    # popularity: share of customers who bought each product (overall and inside each segment)
    pop = np.asarray(U.sum(axis=0)).ravel() / len(customers)
    seg_code, _ = pd.factorize(rfm["Segment"])
    one_hot = csr_matrix((np.ones(len(customers)), (seg_code, np.arange(len(customers)))))
    seg_pop = (one_hot @ U).toarray() / np.bincount(seg_code)[:, None]

    return dict(rfm=rfm, silhouette=silhouette, customers=customers, items=items, cust_idx=cust_idx,
                item_idx=item_idx, U=U, nn=nn, tfidf=tfidf, pop=pop, seg_pop=seg_pop, seg_code=seg_code)


def component_scores(ctx, cust_ids):
    """Score every product for the given customers with each component (all scaled 0..1 per customer)."""
    rows = ctx["cust_idx"].loc[cust_ids].values
    U, Ub = ctx["U"], ctx["U"][rows]
    bought = Ub.toarray() > 0

    # Collaborative filtering: weight each neighbour's purchases by cosine similarity
    dist, neighbours = ctx["nn"].kneighbors(Ub)
    sim = 1 - dist
    sim[neighbours == rows[:, None]] = 0                    # a customer is not their own neighbour
    W = csr_matrix((sim.ravel(), neighbours.ravel(), np.arange(0, sim.size + 1, sim.shape[1])),
                   shape=(len(rows), U.shape[0]))
    cf = (W @ U).toarray()

    # Content-based: customer profile = sum of TF-IDF vectors of bought products; cosine vs all products
    cb = cosine_similarity(Ub @ ctx["tfidf"], ctx["tfidf"])

    # Segment popularity and overall popularity
    seg = ctx["seg_pop"][ctx["seg_code"][rows]]
    pop = np.tile(ctx["pop"], (len(rows), 1))

    comp = {"bought": bought, "cold": bought.sum(axis=1) < MIN_HISTORY}
    for name, s in [("cf", cf), ("cb", cb), ("seg", seg), ("pop", pop)]:
        s = np.where(bought, 0, s)                          # never recommend what was already bought
        comp[name] = (s / np.maximum(s.max(axis=1, keepdims=True), 1e-9)).astype(np.float32)
    return comp


def weighted_hybrid(comp):
    """Weighted sum of normalized scores. Cold-start customers fall back to popularity."""
    hybrid = WEIGHTS["cf"] * comp["cf"] + WEIGHTS["cb"] * comp["cb"] + WEIGHTS["seg"] * comp["seg"]
    hybrid[comp["cold"]] = comp["pop"][comp["cold"]]
    return hybrid


# ============================================================ 4. XGBOOST RERANKER
def pool_features(comp, hybrid):
    """Top POOL_SIZE hybrid candidates per customer and their feature vectors."""
    masked = np.where(comp["bought"], -np.inf, hybrid)
    pool = np.argsort(-masked, axis=1, kind="stable")[:, :POOL_SIZE]
    parts = [comp["cf"], comp["cb"], comp["seg"], comp["pop"], hybrid]
    feats = np.stack([np.take_along_axis(p, pool, axis=1) for p in parts], axis=-1)
    return pool, feats.reshape(-1, len(FEATURES))


def truth_matrix(ctx, df, start, end):
    """Boolean customer x product matrix: what each customer bought in [start, end)."""
    window = df[(df["InvoiceDate"] >= start) & (df["InvoiceDate"] < end)]
    window = window[window["CustomerID"].isin(ctx["customers"]) & window["StockCode"].isin(ctx["items"])]
    pairs = window[["CustomerID", "StockCode"]].drop_duplicates()
    truth = np.zeros(ctx["U"].shape, dtype=bool)
    truth[ctx["cust_idx"].loc[pairs["CustomerID"]].values, ctx["item_idx"].loc[pairs["StockCode"]].values] = True
    return truth


def pick_customers(ctx, df, start, end, max_customers):
    """Customers who buy at least one NEW product in the window (reproducible sample if too many)."""
    truth = truth_matrix(ctx, df, start, end) & ~(ctx["U"].toarray() > 0)
    candidates = np.where(truth.any(axis=1))[0]
    n_eligible = len(candidates)
    if n_eligible > max_customers:
        candidates = np.sort(np.random.RandomState(SEED).choice(candidates, max_customers, replace=False))
    return ctx["customers"][candidates], truth[candidates], n_eligible


def train_xgb(ctx, df, start, end):
    """Train on candidates from `ctx` (history only); label = bought in the later window [start, end)."""
    ids, truth, _ = pick_customers(ctx, df, start, end, N_XGB_CUSTOMERS)
    comp = component_scores(ctx, ids)
    pool, X = pool_features(comp, weighted_hybrid(comp))
    y = np.take_along_axis(truth, pool, axis=1).ravel().astype(int)

    rng = np.random.RandomState(SEED)                       # keep all positives, sample negatives
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    neg = rng.choice(neg, min(len(neg), NEG_RATIO * len(pos)), replace=False)
    keep = np.concatenate([pos, neg])

    model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                          eval_metric="logloss", random_state=SEED)
    return model.fit(X[keep], y[keep])


def xgb_rerank(model, comp, hybrid):
    """Reorder the top-POOL_SIZE candidates by XGBoost purchase probability (pool scores = 1 + prob)."""
    pool, X = pool_features(comp, hybrid)
    prob = model.predict_proba(X)[:, 1].reshape(pool.shape)
    scores = hybrid.copy()
    np.put_along_axis(scores, pool, 1 + prob, axis=1)
    scores[comp["cold"]] = hybrid[comp["cold"]]             # cold-start customers keep the fallback
    return scores


# ============================================================ 5. EVALUATION
def rank_metrics(scores, bought, truth):
    """Mean Precision@K and NDCG@K (binary relevance) for K = 5 and 10."""
    scores = np.where(bought, -np.inf, scores)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    hits = np.take_along_axis(truth, top, axis=1).astype(float)
    out = {}
    for k in (5, 10):
        discounts = 1 / np.log2(np.arange(2, k + 2))
        dcg = (hits[:, :k] * discounts).sum(axis=1)
        ideal = np.cumsum(discounts)[np.minimum(truth.sum(axis=1), k) - 1]   # best possible DCG
        out[f"Precision@{k}"] = (hits[:, :k].sum(axis=1) / k).mean()
        out[f"NDCG@{k}"] = (dcg / ideal).mean()
    return out


def evaluate_period(ctx, df, start, end, xgb_model):
    """Evaluate all 5 models on purchases in [start, end) using only the history inside ctx."""
    ids, truth, n_eligible = pick_customers(ctx, df, start, end, N_EVAL)
    comp = component_scores(ctx, ids)
    hybrid = weighted_hybrid(comp)
    models = {POP: comp["pop"], CF: comp["cf"], CB: comp["cb"], HYB: hybrid,
              XGB: xgb_rerank(xgb_model, comp, hybrid)}
    table = pd.DataFrame([{"Model": name, **rank_metrics(s, comp["bought"], truth)} for name, s in models.items()])
    return table, len(ids), n_eligible


# ============================================================ 6. FINAL RECOMMENDATIONS + DATABASE
def generate_recommendations(ctx, method, xgb_model):
    """Top-N recommendations for every customer using the selected method (processed in chunks)."""
    chunks = np.array_split(ctx["customers"], max(1, len(ctx["customers"]) // 1000))
    out = []
    for ids in chunks:
        comp = component_scores(ctx, ids)
        scores = weighted_hybrid(comp)
        if method == XGB:
            scores = xgb_rerank(xgb_model, comp, scores)
            scores = np.where(comp["cold"][:, None], scores, scores - 1)   # remove the "+1" ranking offset
        scores = np.where(comp["bought"], -np.inf, scores)
        top = np.argsort(-scores, axis=1, kind="stable")[:, :TOP_N]
        out.append(pd.DataFrame({"CustomerID": np.repeat(ids, TOP_N),
                                 "Rank": np.tile(np.arange(1, TOP_N + 1), len(ids)),
                                 "StockCode": ctx["items"][top].ravel(),
                                 "Score": np.take_along_axis(scores, top, axis=1).ravel().astype(float).round(4)}))
    return pd.concat(out, ignore_index=True)


def build_database(df, products, rfm, recs):
    """Write customers (with segment), products, transactions and recommendations to SQLite."""
    DB_FILE.unlink(missing_ok=True)
    customers = rfm.join(df.groupby("CustomerID")["Country"].first()).reset_index()
    transactions = df[["InvoiceNo", "CustomerID", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "Revenue"]].copy()
    transactions["InvoiceDate"] = transactions["InvoiceDate"].astype(str)
    con = sqlite3.connect(DB_FILE)
    customers.to_sql("customers", con, index=False)
    products.reset_index().to_sql("products", con, index=False)
    transactions.to_sql("transactions", con, index=False)
    recs.to_sql("recommendations", con, index=False)
    con.execute("CREATE INDEX idx_tx_customer ON transactions(CustomerID)")
    con.execute("CREATE INDEX idx_rec_customer ON recommendations(CustomerID)")
    con.commit()
    con.close()


# ============================================================ 7. MAIN
def main():
    RESULTS.mkdir(exist_ok=True)
    df, n_raw = load_and_clean()
    products = build_product_table(df)
    end = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    before = lambda date: df[df["InvoiceDate"] < date]       # history available before a date

    # --- validation: history = train period; reranker trained only on the window before validation
    ctx_a = build_context(before(XGB_START), products)
    xgb_val = train_xgb(ctx_a, df, XGB_START, VAL_START)
    ctx_val = build_context(before(VAL_START), products)
    val_table, n_val, n_val_all = evaluate_period(ctx_val, df, VAL_START, TEST_START, xgb_val)

    # --- test: history = train + validation; reranker retrained on the validation window
    xgb_test = train_xgb(ctx_val, df, VAL_START, TEST_START)
    ctx_test = build_context(before(TEST_START), products)
    test_table, n_test, n_test_all = evaluate_period(ctx_test, df, TEST_START, end, xgb_test)

    # --- model selection on VALIDATION data only (weighted hybrid vs XGBoost reranked), by NDCG@10
    val_hybrids = val_table.set_index("Model").loc[[HYB, XGB], "NDCG@10"]
    best = val_hybrids.idxmax()

    # --- final system: all data as history, reranker trained on the most recent window
    xgb_final = train_xgb(ctx_test, df, TEST_START, end)
    ctx_final = build_context(df, products)
    recs = generate_recommendations(ctx_final, best, xgb_final)
    build_database(df, products, ctx_final["rfm"], recs)

    # --- save metrics + summary
    metrics = pd.concat([val_table.assign(Split="validation"), test_table.assign(Split="test")])
    metrics = metrics[["Split", "Model", "Precision@5", "Precision@10", "NDCG@5", "NDCG@10"]]
    metrics.to_csv(RESULTS / "metrics.csv", index=False)

    test_idx = test_table.set_index("Model")
    improvement = {m: (test_idx.loc[best, m] / test_idx.loc[POP, m] - 1) * 100
                   for m in ["Precision@5", "Precision@10", "NDCG@5", "NDCG@10"]}
    summary = {"original_rows": n_raw, "cleaned_rows": len(df), "customers": int(df["CustomerID"].nunique()),
               "products": int(df["StockCode"].nunique()), "transactions": int(df["InvoiceNo"].nunique()),
               "segments": int(ctx_final["rfm"]["Segment"].nunique()),
               "silhouette_score": float(ctx_final["silhouette"]),
               "selected_model": best, "validation_ndcg10_hybrid_vs_xgb": val_hybrids.to_dict(),
               "improvement_over_popularity_pct": improvement,
               "validation_eval_customers": n_val, "validation_eligible_customers": n_val_all,
               "test_eval_customers": n_test, "test_eligible_customers": n_test_all,
               "splits": {"train": f"before {VAL_START.date()}",
                          "validation": f"{VAL_START.date()} to {TEST_START.date()}",
                          "test": f"{TEST_START.date()} onwards"}}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))

    # --- print everything needed for the resume
    print(f"\nOriginal dataset size : {n_raw:,} rows")
    print(f"Cleaned dataset size  : {len(df):,} rows")
    print(f"Customers / Products  : {summary['customers']:,} / {summary['products']:,}")
    print(f"Valid transactions    : {summary['transactions']:,} invoices")
    print(f"Customer segments     : {summary['segments']}   (Silhouette Score = {summary['silhouette_score']:.4f})")
    print(f"\nVALIDATION ({n_val} of {n_val_all} eligible customers, sampled)\n"
          + val_table.to_string(index=False, float_format="%.4f"))
    print(f"\nBest approach on validation (NDCG@10): {best}")
    print(f"\nTEST ({n_test} of {n_test_all} eligible customers, sampled)\n"
          + test_table.to_string(index=False, float_format="%.4f"))
    print(f"\nFinal test performance of '{best}': "
          + ", ".join(f"{m}={test_idx.loc[best, m]:.4f}" for m in improvement))
    print("Improvement over popularity baseline (test): "
          + ", ".join(f"{m} {v:+.1f}%" for m, v in improvement.items()))
    print("\nSaved: results/metrics.csv, results/summary.json, data/shopsense.db")


if __name__ == "__main__":
    main()
