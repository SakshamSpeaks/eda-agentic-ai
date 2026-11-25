import pandas as pd

df = pd.read_csv("/home/ysaksham/eda_agentic_ai/data/eco_dataset_all.csv")

print("=" * 60)
print("SHAPE")
print("=" * 60)
print(df.shape)

print("\n" + "=" * 60)
print("COLUMNS")
print("=" * 60)
print(df.columns.tolist())

print("\n" + "=" * 60)
print("HEAD (first 5 rows)")
print("=" * 60)
print(df.head().to_string())

print("\n" + "=" * 60)
print("DTYPES")
print("=" * 60)
print(df.dtypes)

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

print("\n" + "=" * 60)
print("BASIC STATS (numeric columns)")
print("=" * 60)
print(df.describe().to_string())

print("\n" + "=" * 60)
print("UNIQUE VALUES (non-numeric columns)")
print("=" * 60)
for col in df.select_dtypes(include="object").columns:
    print(f"  {col}: {df[col].unique()[:10]}")

print("\n" + "=" * 60)
print("ROW COUNT PER DESIGN")
print("=" * 60)
# tries common design column names
for candidate in ["design", "design_name", "circuit", "benchmark"]:
    if candidate in df.columns:
        print(df[candidate].value_counts())
        break
else:
    print("No obvious design column found, check column names above")
