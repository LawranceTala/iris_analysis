# iris_analysis.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# --- Step 1: Load Dataset ---
try:
    iris = load_iris(as_frame=True)
    df = iris.frame  # convert to pandas DataFrame
    print("✅ Dataset loaded successfully!\n")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")

# Display first few rows
print("🔹 First 5 rows:")
print(df.head())

# --- Step 2: Inspect Data ---
print("\n🔍 Data Types:")
print(df.dtypes)

print("\n🔍 Missing Values:")
print(df.isnull().sum())

# --- Step 3: Clean Data (if needed) ---
if df.isnull().values.any():
    df = df.dropna()
    print("⚠️ Missing values dropped.")
else:
    print("✅ No missing values found.")

# --- Step 4: Basic Data Analysis ---
print("\n📊 Descriptive Statistics:")
print(df.describe())

# Grouping by target (species)
print("\n📊 Average Measurements by Species (Group by target):")
grouped_means = df.groupby('target').mean()
print(grouped_means)

# Add species names for readability
df['species'] = df['target'].map(dict(zip(range(3), iris.target_names)))

# --- Step 5: Data Visualization ---

# 1️⃣ Line Chart: Sepal Length over Index (simulated time)
df['index'] = df.index
plt.figure(figsize=(8, 4))
sns.lineplot(data=df, x='index', y='sepal length (cm)', hue='species')
plt.title('Sepal Length Trend over Index')
plt.xlabel('Index (simulated time)')
plt.ylabel('Sepal Length (cm)')
plt.legend(title='Species')
plt.tight_layout()
plt.show()

# 2️⃣ Bar Chart: Average Petal Length per Species
plt.figure(figsize=(6, 4))
sns.barplot(x='species', y='petal length (cm)', data=df, estimator='mean')
plt.title('Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.tight_layout()
plt.show()

# 3️⃣ Histogram: Sepal Width Distribution
plt.figure(figsize=(6, 4))
sns.histplot(df['sepal width (cm)'], bins=15, kde=True)
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# 4️⃣ Scatter Plot: Sepal Length vs Petal Length
plt.figure(figsize=(6, 4))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.tight_layout()
plt.show()
