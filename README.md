# ShopSense – Personalized E-Commerce Recommendation Platform

ShopSense is an end-to-end machine learning application that provides personalized product recommendations based on customer purchasing behaviour, product similarities and customer segmentation.

The platform combines collaborative filtering, content-based filtering and XGBoost-based reranking to recommend relevant products. It integrates a SQLite database, FastAPI backend and an interactive Streamlit dashboard for personalized recommendations and customer analytics.

## Features

- Data cleaning and preprocessing of real-world e-commerce transactions.
- Customer segmentation using RFM analysis and K-Means clustering.
- Collaborative filtering using customer purchase similarities.
- Content-based filtering using TF-IDF and cosine similarity.
- Hybrid recommendation engine with XGBoost reranking.
- Popularity-based fallback for customers with limited purchase history.
- Model evaluation using Precision@K and NDCG@K.
- SQLite database for storing customer, product and recommendation data.
- FastAPI backend for retrieving recommendations and analytics.
- Interactive Streamlit dashboard.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Recommendation Techniques | Collaborative Filtering, Content-Based Filtering |
| Database | SQL, SQLite |
| Backend | FastAPI |
| Frontend and Visualization | Streamlit |

## Dataset

The project uses the publicly available UCI Online Retail dataset, containing real-world transactions from a UK-based online retailer between December 2010 and December 2011.

[Download Dataset](https://archive.ics.uci.edu/dataset/352/online+retail)

### Dataset Overview

| Metric | Value |
|---|---:|
| Original transaction records | 541,909 |
| Cleaned transaction records | 391,150 |
| Unique customers | 4,334 |
| Unique products | 3,659 |
| Unique orders | 18,402 |
| Total revenue analysed | £8.74 million |
| Customer segments | 4 |

### Dataset Attributes

| Attribute | Description |
|---|---|
| InvoiceNo | Unique invoice identifier |
| StockCode | Product identifier |
| Description | Product description |
| Quantity | Number of units purchased |
| InvoiceDate | Date and time of purchase |
| UnitPrice | Price per unit |
| CustomerID | Unique customer identifier |
| Country | Customer's country |

## System Architecture

```mermaid
flowchart TD
    A[UCI Online Retail Dataset] --> B[Data Preprocessing]
    B --> C[RFM Customer Segmentation]
    B --> D[Collaborative Filtering]
    B --> E[Content-Based Filtering]
    C --> F[Hybrid Recommendation Engine]
    D --> F
    E --> F
    F --> G[XGBoost Reranking]
    F --> H[Model Evaluation]
    G --> H
    H --> I[Selected Recommendation Model]
    I --> J[SQLite Database]
    J --> K[FastAPI Backend]
    K --> L[Streamlit Dashboard]
```

## Project Workflow

### 1. Data Preprocessing

The raw transaction dataset is cleaned using Pandas. Missing customer IDs and product descriptions, duplicate records, cancelled orders, invalid quantities, invalid prices and non-product entries are removed.

Transaction revenue is calculated using:

```
Revenue = Quantity × UnitPrice
```

### 2. Customer Segmentation

Customers are segmented using RFM analysis:

- **Recency:** Number of days since the customer's last purchase.
- **Frequency:** Number of orders placed by the customer.
- **Monetary:** Total amount spent by the customer.

The RFM features are log-transformed and standardized using StandardScaler before applying K-Means clustering.

The optimal number of clusters is selected by comparing Silhouette Scores for three to five clusters.

The final implementation identified four customer segments:

- Champions
- Loyal
- At Risk
- Dormant

The customer segments are incorporated into the recommendation engine through segment-specific product popularity.

### 3. Collaborative Filtering

A sparse customer-product interaction matrix is constructed using historical purchases.

Cosine similarity is used to identify customers with similar purchasing behaviour. Products purchased by the 30 nearest customers are used to generate recommendation scores based on customer similarity.

### 4. Content-Based Filtering

Product descriptions are converted into numerical feature vectors using TF-IDF.

A customer profile is constructed from the product descriptions associated with their historical purchases. Cosine similarity is then used to identify products that match the customer's interests.

### 5. Hybrid Recommendation Engine

Collaborative filtering, content-based filtering and segment-specific product popularity scores are normalized and combined using a weighted scoring approach.

```
Hybrid Score = 0.4 × Collaborative Score
             + 0.3 × Content-Based Score
             + 0.3 × Segment Popularity Score
```

Customers with fewer than three distinct historical product purchases receive popularity-based recommendations.

### 6. XGBoost Reranking

An XGBoost classifier is trained using historical purchase interactions and sampled negative interactions.

The model uses the following input features:

- Collaborative filtering score
- Content-based filtering score
- Segment popularity score
- Overall product popularity score
- Weighted hybrid score

The classifier estimates purchase probabilities for the top 50 hybrid recommendation candidates and reranks them to generate personalized product suggestions.

### 7. Model Evaluation

Recommendation performance is evaluated using:

- Precision@5
- Precision@10
- NDCG@5
- NDCG@10

The following recommendation approaches are compared:

| Model | Description |
|---|---|
| Popularity Baseline | Recommends frequently purchased products |
| Collaborative Filtering | Recommends products based on similar customers |
| Content-Based Filtering | Recommends products based on product descriptions |
| Weighted Hybrid | Combines collaborative, content and segment scores |
| XGBoost Hybrid | Reranks hybrid recommendations using XGBoost |

The weighted hybrid and XGBoost hybrid models are compared using validation NDCG@10 to select the final recommendation approach.

### Chronological Data Splits

| Split | Period |
|---|---|
| Training | Before September 1, 2011 |
| Validation | September 1 to October 31, 2011 |
| Testing | November 1, 2011 onwards |

Evaluation focuses on recommending products that customers have not previously purchased.

Up to 1,000 eligible customers are evaluated per split using a reproducible random seed.

## Streamlit Dashboard

The application provides three interactive dashboard sections.

### Overview and Customer Analytics

- Total customers, products, orders and revenue.
- Most popular products.
- Customer segment distribution.
- RFM characteristics of customer segments.

### Personalized Recommendations

- Customer ID selection.
- Customer segment and purchasing behaviour.
- Customer purchase history.
- Top 10 personalized product recommendations.
- Product recommendation scores.

### Model Performance

- Recommendation model comparison.
- Precision@K and NDCG@K metrics.
- Validation and test performance.
- Customer segmentation Silhouette Score.
- Relative performance improvement over the popularity baseline.

## Database

SQLite is used to store processed data and generated recommendations.

| Table | Description |
|---|---|
| customers | Customer details, RFM values and segments |
| products | Product descriptions and prices |
| transactions | Cleaned historical transactions |
| recommendations | Generated personalized recommendations |

## API Endpoints

The FastAPI backend provides the following REST API endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/customers` | Retrieve customer IDs and segments |
| GET | `/recommendations/{customer_id}` | Retrieve personalized recommendations and purchase history |
| GET | `/analytics` | Retrieve customer and product analytics |
| GET | `/metrics` | Retrieve model evaluation results |

The backend retrieves precomputed recommendations from the database without retraining the model for every request.

## Project Structure

```
ShopSense/
├── data/
│   └── .gitkeep
├── results/
│   └── .gitkeep
├── model.py
├── api.py
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

| File | Purpose |
|---|---|
| model.py | Data preprocessing, segmentation, model training, evaluation and database creation |
| api.py | FastAPI backend and SQL queries |
| app.py | Interactive Streamlit dashboard |
| requirements.txt | Required Python dependencies |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Radhika-238/ShopSense.git
cd ShopSense
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install OpenMP on macOS

XGBoost requires the OpenMP runtime on macOS.

If Homebrew is installed, run:

```bash
brew install libomp
```

If Homebrew is not installed, follow the installation instructions at [brew.sh](https://brew.sh/).

### 5. Download the Dataset

Download the dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail).

Alternatively, download it using the terminal:

```bash
mkdir -p data
curl -L -o data/online_retail.zip "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
unzip -o data/online_retail.zip -d data
```

Ensure that the extracted dataset is located at:

```
data/Online Retail.xlsx
```

## Running the Application

### Step 1: Train and Evaluate the Models

Run the following command from the project directory:

```bash
python model.py
```

This executes the complete machine learning pipeline, generates recommendations, creates the SQLite database and saves the evaluation results.

### Step 2: Start the FastAPI Backend

Open a new terminal in the project directory.

```bash
source venv/bin/activate
uvicorn api:app --reload
```

API documentation is available at:

http://127.0.0.1:8000/docs

Keep this terminal running.

### Step 3: Start the Streamlit Dashboard

Open another terminal in the project directory.

```bash
source venv/bin/activate
streamlit run app.py
```

Access the dashboard at:

http://localhost:8501

## Generated Outputs

The following files are generated automatically after executing the machine learning pipeline:

| File | Description |
|---|---|
| `data/shopsense.db` | SQLite database containing processed data and recommendations |
| `results/metrics.csv` | Validation and test evaluation metrics for all recommendation models |
| `results/summary.json` | Dataset statistics, segmentation results, selected model and performance summary |

The dataset, virtual environment and generated database are excluded from the repository to keep it lightweight and reproducible.

## Limitations

- Recommendations are based on historical purchase interactions and product descriptions.
- Customers with limited purchase history receive popularity-based recommendations.
- Hybrid model weights and XGBoost hyperparameters are fixed to maintain simplicity and explainability.
- Product metadata is currently derived from the full dataset, which may introduce temporal data leakage during evaluation.
- Numerical runtime warnings were observed during clustering on Apple Silicon and require further investigation.
- Evaluation results should be considered preliminary until these issues are resolved.

## Dataset Reference

Chen, D. (2015). Online Retail. UCI Machine Learning Repository.

https://doi.org/10.24432/C5BW33

Dataset License: CC BY 4.0

## License

This project is licensed under the MIT License. See the LICENSE file for details.

## Author

**Radhika Agarwal**

Computer Science and Engineering – Data Science

Manipal Institute of Technology, Bengaluru

[GitHub Profile](https://github.com/Radhika-238)
