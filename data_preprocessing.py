# data_preprocessing.py
import pandas as pd

def load_and_clean_data(file_paths):
    """Load multiple datasets and clean them."""
    dfs = [pd.read_csv(path) for path in file_paths]
    df = pd.concat(dfs, ignore_index=True)
    
    # Example cleaning steps
    df.dropna(inplace=True)  
    df = df.drop_duplicates()
    
    print(f"✅ Data loaded and cleaned: {df.shape[0]} records")
    return df
