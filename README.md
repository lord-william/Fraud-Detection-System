# 🛡️ Fraud Detection System

A real-time fraud detection system built with **XGBoost** and **Streamlit**, trained on the IEEE-CIS Fraud Detection dataset.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-green.svg)

## 📊 Dashboard Preview

The system features a real-time monitoring dashboard with:
- **KPI Metrics**: Total transactions, fraud cases, fraud rate, average fraud amount
- **Time Series Analysis**: Transaction volume over time
- **Amount Distribution**: Histogram of transaction amounts by fraud status
- **Product Risk Analysis**: Donut chart showing fraud rates by product type
- **Feature Importance**: Top risk factors identified by the model
- **Transaction Simulator**: Test the model with sample transactions

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/lord-william/Fraud-Detection-System.git
cd Fraud-Detection-System
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Prepare the data
Download the [IEEE-CIS Fraud Detection dataset](https://www.kaggle.com/c/ieee-fraud-detection/data) and place the CSV files in the `data/` folder.

### 4. Run the pipeline
```bash
# Preprocess data
python src/preprocessing.py

# Train model
python src/model.py

# Launch dashboard
python -m streamlit run src/dashboard.py
```

## 📁 Project Structure

```
├── data/                    # Dataset files (not tracked)
├── src/
│   ├── dashboard.py         # Streamlit dashboard
│   ├── preprocessing.py     # Data cleaning & feature engineering
│   ├── model.py             # XGBoost model training
│   └── ingest_data.py       # Data loading utilities
├── sql/                     # SQL query examples
├── r_analysis/              # R EDA scripts
├── requirements.txt         # Python dependencies
└── README.md
```

## 🔧 Tech Stack

- **ML**: XGBoost, Scikit-learn, SMOTE (imbalanced-learn)
- **Data**: Pandas, NumPy
- **Visualization**: Plotly, Streamlit
- **Analysis**: R (ggplot2)

## 📈 Model Performance

- **ROC-AUC**: ~0.90
- **Algorithm**: XGBoost Classifier
- **Features**: 400+ transaction and identity features

## 📝 License

MIT License
