import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os
import gc

DATA_DIR = 'data'
TRANSACTION_FILE = os.path.join(DATA_DIR, 'train_transaction.csv')
IDENTITY_FILE = os.path.join(DATA_DIR, 'train_identity.csv')
PROCESSED_FILE = os.path.join(DATA_DIR, 'processed_data.pkl')

def load_and_merge():
    print("Loading datasets...")
    train_transaction = pd.read_csv(TRANSACTION_FILE)
    train_identity = pd.read_csv(IDENTITY_FILE)
    
    print("Merging datasets...")
    train = train_transaction.merge(train_identity, on='TransactionID', how='left')
    
    del train_transaction, train_identity
    gc.collect()
    
    return train

def preprocess(df):
    print("Preprocessing...")
    
    # Drop columns with too many missing values (>90%)
    missing_props = df.isnull().sum() / len(df)
    drop_cols = missing_props[missing_props > 0.9].index
    print(f"Dropping {len(drop_cols)} columns with >90% missing values")
    df = df.drop(columns=drop_cols)
    
    # Fill missing values
    # For numeric, fill with -999
    # For categorical, fill with 'unknown'
    
    cat_cols = df.select_dtypes(include=['object']).columns
    num_cols = df.select_dtypes(exclude=['object']).columns
    
    # Exclude target and ID
    if 'isFraud' in num_cols:
        num_cols = num_cols.drop('isFraud')
    if 'TransactionID' in num_cols:
        num_cols = num_cols.drop('TransactionID')
        
    print("Filling missing values...")
    df[num_cols] = df[num_cols].fillna(-999)
    df[cat_cols] = df[cat_cols].fillna('unknown')
    
    # Label Encoding
    print("Encoding categorical variables...")
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])
        
    return df

def main():
    if os.path.exists(PROCESSED_FILE):
        print(f"Processed file {PROCESSED_FILE} already exists. Skipping.")
        return

    df = load_and_merge()
    df = preprocess(df)
    
    print(f"Saving processed data to {PROCESSED_FILE}...")
    df.to_pickle(PROCESSED_FILE)
    print("Done.")

if __name__ == "__main__":
    main()
