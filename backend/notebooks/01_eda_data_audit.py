import pandas as pd

df = pd.read_csv("../data/delivery.csv")
print("Dataset Shape:", df.shape)
print("\nExact Columns:\n", df.columns.tolist())
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nFirst 2 Rows:\n", df.head(2).to_dict(orient="records"))
