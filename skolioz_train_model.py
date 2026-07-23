import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import os

dosya_adi = 'skolioz_data.csv'

if not os.path.exists(dosya_adi):
    print(f"ERROR: {dosya_adi} isn't founded. Please save skolioz_data.csv first.")
    exit()

try:
    df = pd.read_csv(dosya_adi)
    print(f"Data set is loaded. Total {len(df)} records exist.")
except:
    print("CSV file couldn't read.")
    exit()


df['posture_code'] = df['posture_type'].map({'Standing': 1, 'Sitting': 0})

df = df.dropna()

X = df[['shoulder_slope', 'hip_slope', 'posture_code']]

y = df['class_name']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=100))

print("Model is training...")
pipeline.fit(X_train, y_train)

tahminler = pipeline.predict(X_test)
basari_orani = accuracy_score(y_test, tahminler)

print("-" * 30)
print(f" Accuracy: %{basari_orani * 100:.2f}")
print("-" * 30)

model_dosyasi = 'skolioz_model.pkl'
with open(model_dosyasi, 'wb') as f:
    pickle.dump(pipeline, f)

print(f"Model is saved as '{model_dosyasi}' ")
