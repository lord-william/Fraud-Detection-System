import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
import os
import pickle

DATA_DIR = 'data'
PROCESSED_FILE = os.path.join(DATA_DIR, 'processed_data.pkl')
MODEL_FILE = os.path.join(DATA_DIR, 'model.pkl')

def train_model():
    print("Loading processed data...")
    if not os.path.exists(PROCESSED_FILE):
        print("Processed data not found. Run preprocessing.py first.")
        return

    df = pd.read_pickle(PROCESSED_FILE)
    
    # Ensure sorted by time for time-series split
    df = df.sort_values('TransactionDT')

    X = df.drop(columns=['isFraud', 'TransactionID', 'TransactionDT'])
    y = df['isFraud']
    
    # Time-based split (first 80% train, last 20% test)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"Training shape: {X_train.shape}, Test shape: {X_test.shape}")
    
    # Using a smaller model for speed in this demo
    clf = xgb.XGBClassifier(
        n_estimators=50,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        tree_method='hist', # Faster
        n_jobs=-1
    )
    
    print("Training XGBoost model...")
    clf.fit(X_train, y_train)
    
    print("Evaluating...")
    y_pred_proba = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"ROC-AUC Score: {auc:.4f}")
    
    print("Saving model...")
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(clf, f)
    print("Model saved.")

if __name__ == "__main__":
    train_model()
