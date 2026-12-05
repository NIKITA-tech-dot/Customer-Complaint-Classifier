import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

from text_cleaning import clean_text


# Step 1: Load dataset
df = pd.read_csv("complaints.csv")

# Step 2: Check dataset
print("Dataset Loaded Successfully!")
print(df.head())

# Step 3: Clean complaint text
df["cleaned_text"] = df["message"].apply(clean_text)

# Step 4: Separate input and output
X = df["cleaned_text"]
y = df["category"]

# Step 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Create Machine Learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Step 7: Train model
model.fit(X_train, y_train)

# Step 8: Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)
print(classification_report(y_test, predictions))

# Step 9: Save trained model
with open("complaint_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model Saved Successfully!")