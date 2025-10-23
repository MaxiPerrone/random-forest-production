import pickle
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd

dataset = load_iris()
df = pd.DataFrame(np.c_[dataset['data'], dataset['target']], columns=dataset['feature_names'] + ['target'])
df_reduced = df[['petal length (cm)', 'petal width (cm)', 'target']]
df_reduced = df_reduced.loc[df_reduced['target'].isin([0, 1])]

X = df_reduced.drop('target', axis=1)
y = df_reduced['target'].copy()

model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X, y)

y_predict = model.predict(X)
accuracy = accuracy_score(y, y_predict)
print(f"Random Forest model accuracy: {accuracy:.2f}")

with open("models/rf_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Model saved to 'rf_model.pkl'.")

with open("models/rf_model.pkl", "rb") as f:
    loaded_model = pickle.load(f)

example = pd.DataFrame([[1,1]], columns=["petal length (cm)", "petal width (cm)"])
pred = loaded_model.predict(example)
print("Loaded model new prediction:", pred)