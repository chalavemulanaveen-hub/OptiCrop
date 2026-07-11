import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("dataset/Crop_recommendation.csv")

# Dataset Information
print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.describe())

# Univariate Analysis

plt.figure(figsize=(8,6))
sns.countplot(x='label', data=df)
plt.xticks(rotation=90)
plt.title("Crop Distribution")
plt.show()

# Bivariate Analysis
plt.figure(figsize=(8,6))
sns.scatterplot(x='temperature', y='humidity', hue='label', data=df)
plt.title("Temperature vs Humidity")
plt.show()

# Multivariate Analysis

plt.figure(figsize=(10,8))

corr = df.drop('label', axis=1).corr()

sns.heatmap(corr, annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")

plt.show()