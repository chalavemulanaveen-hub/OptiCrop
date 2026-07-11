import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

# Load Dataset
df = pd.read_csv("dataset/Crop_recommendation.csv")

print("Original Dataset Shape:")
print(df.shape)

# ----------------------------
# Check Missing Values
# ----------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# ----------------------------
# Remove Duplicates
# ----------------------------
df = df.drop_duplicates()

print("\nDataset Shape After Removing Duplicates:")
print(df.shape)

# ----------------------------
# Separate Features and Target
# ----------------------------
X = df.drop("label", axis=1)
y = df["label"]

# ----------------------------
# Encode Target Labels
# ----------------------------
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# ----------------------------
# Feature Scaling
# ----------------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Save the scaler
joblib.dump(scaler, "saved_models/scaler.pkl")

# ----------------------------
# Train-Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nPreprocessing Completed Successfully.")