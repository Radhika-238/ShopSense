"""
ShopSense - api.py
FastAPI backend. It only READS what model.py saved (SQLite database + results files),
so no model is retrained per request.
Run with:  uvicorn api:app --reload
"""
import json
import sqlite3
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

BASE = Path(__file__).parent
DB_FILE = BASE / "data" / "shopsense.db"
RESULTS = BASE / "results"

app = FastAPI(title="ShopSense API")


def query(sql, params=()):
    """Run a SQL query and return a list of dictionaries."""
    if not DB_FILE.exists():
        raise HTTPException(status_code=503, detail="Database not found. Run 'python model.py' first.")
    con = sqlite3.connect(DB_FILE)
    con.row_factory = sqlite3.Row
    rows = [dict(row) for row in con.execute(sql, params).fetchall()]
    con.close()
    return rows


@app.get("/customers")
def customers():
    return query("SELECT CustomerID, Segment FROM customers ORDER BY CustomerID")


@app.get("/recommendations/{customer_id}")
def recommendations(customer_id: int):
    customer = query("SELECT CustomerID, Country, Segment, Recency, Frequency, Monetary "
                     "FROM customers WHERE CustomerID = ?", (customer_id,))
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")
    history = query("""SELECT t.StockCode, p.Description, SUM(t.Quantity) AS Quantity,
                              ROUND(SUM(t.Revenue), 2) AS Spend, MAX(t.InvoiceDate) AS LastPurchase
                       FROM transactions t JOIN products p ON p.StockCode = t.StockCode
                       WHERE t.CustomerID = ?
                       GROUP BY t.StockCode ORDER BY LastPurchase DESC LIMIT 50""", (customer_id,))
    recs = query("""SELECT r.Rank, r.StockCode, p.Description, ROUND(p.UnitPrice, 2) AS UnitPrice, r.Score
                    FROM recommendations r JOIN products p ON p.StockCode = r.StockCode
                    WHERE r.CustomerID = ? ORDER BY r.Rank""", (customer_id,))
    return {"customer": customer[0], "purchase_history": history, "recommendations": recs}


@app.get("/analytics")
def analytics():
    totals = query("""SELECT (SELECT COUNT(*) FROM customers) AS customers,
                             (SELECT COUNT(*) FROM products) AS products,
                             COUNT(DISTINCT InvoiceNo) AS transactions,
                             ROUND(SUM(Revenue), 2) AS revenue FROM transactions""")[0]
    top_products = query("""SELECT p.Description, SUM(t.Quantity) AS UnitsSold
                            FROM transactions t JOIN products p ON p.StockCode = t.StockCode
                            GROUP BY t.StockCode ORDER BY UnitsSold DESC LIMIT 10""")
    segments = query("""SELECT Segment, COUNT(*) AS Customers, ROUND(AVG(Recency), 1) AS AvgRecency,
                               ROUND(AVG(Frequency), 1) AS AvgFrequency, ROUND(AVG(Monetary), 2) AS AvgMonetary
                        FROM customers GROUP BY Segment ORDER BY AvgMonetary DESC""")
    return {"totals": totals, "top_products": top_products, "segments": segments}


@app.get("/metrics")
def metrics():
    if not (RESULTS / "metrics.csv").exists():
        raise HTTPException(status_code=503, detail="Metrics not found. Run 'python model.py' first.")
    table = pd.read_csv(RESULTS / "metrics.csv").to_dict(orient="records")
    summary = json.loads((RESULTS / "summary.json").read_text())
    return {"metrics": table, "summary": summary}
