import pandas as pd
import os

DATA_DIR = 'data'
TRANSACTION_FILE = os.path.join(DATA_DIR, 'train_transaction.csv')
IDENTITY_FILE = os.path.join(DATA_DIR, 'train_identity.csv')

def load_data():
    print("Loading data...")
    if not os.path.exists(TRANSACTION_FILE) or not os.path.exists(IDENTITY_FILE):
        print(f"Error: Data files not found in {DATA_DIR}")
        return

    # Load a sample to verify
    try:
        df_trans = pd.read_csv(TRANSACTION_FILE, nrows=1000)
        df_id = pd.read_csv(IDENTITY_FILE, nrows=1000)

        print(f"Transaction Data Shape (First 1000 rows): {df_trans.shape}")
        print(f"Identity Data Shape (First 1000 rows): {df_id.shape}")
        
        print("\nTransaction Columns:")
        print(df_trans.columns.tolist()[:10]) # Print first 10 cols
        
        print("\nIdentity Columns:")
        print(df_id.columns.tolist()[:10])

        print("\nData loaded successfully (Sample).")
    except Exception as e:
        print(f"Error loading CSVs: {e}")

if __name__ == "__main__":
    load_data()
