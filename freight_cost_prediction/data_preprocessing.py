import pandas as pd
from sklearn.model_selection import train_test_split
import sqlite3

def load_vendor_invoice_data(db_data):
    conn = sqlite3.connect(db_data)
    query = "SELECT * FROM vendor_invoice"
    df = pd.read_sql_query(query,conn)
    conn.close()
    return df

def prepare_feature(df):
    x = df[["Dollars"]]
    y = df["Freight"]
    return x,y

def split_data(x,y):
    return train_test_split(x,y,train_size=0.2,random_state=42)

