import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score

# -----------------------
# Load Dataset
# -----------------------

df = pd.read_csv("dataset/Crop_recommendation.csv")

X = df.drop("label", axis=1)

y = df["label"]

# Encode Labels

encoder = LabelEncoder()

y = encoder.fit_transform(y)

# Scale Data

scaler = StandardScaler()

X = scaler.fit_transform(X)

# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Models

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(),

    "Random Forest":
        RandomForestClassifier(),

    "KNN":
        KNeighborsClassifier()

}

best_accuracy = 0
best_model = None

for name, model in models.items():

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)

    print(name, ":", round(accuracy * 100, 2), "%")

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_model = model

# Save Best Model

joblib.dump(best_model, "saved_models/model.pkl")

joblib.dump(scaler, "saved_models/scaler.pkl")

joblib.dump(encoder, "saved_models/label_encoder.pkl")

print("\nBest Accuracy:", round(best_accuracy * 100,2), "%")
print("Best Model Saved Successfully")