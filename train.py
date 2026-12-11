
import pandas as pd
import json
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


# 1. Tải dữ liệu
url = 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'
df = pd.read_csv(url)


# 2. Tiền xử lý dữ liệu
df = df.drop('customerID', axis=1)

df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'], errors='coerce'
)

df['TotalCharges'] = df['TotalCharges'].fillna(
    df['TotalCharges'].median()
)


# 3. Thiết lập đặc trưng
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL = ["Contract", "InternetService", "PaymentMethod"]
TARGET = "Churn"

x = df[NUMERIC + CATEGORICAL]
y = (df[TARGET] == "Yes").astype(int)


# 4. Chia dữ liệu train/test
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 5. Tạo pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ]
)

pipe = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=42))
    ]
)


# 6. Huấn luyện mô hình
pipe.fit(x_train, y_train)


# 7. Dự đoán trên tập test
y_pred = pipe.predict(x_test)
y_prob = pipe.predict_proba(x_test)[:, 1]


# 8. Đánh giá mô hình
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "f1": f1_score(y_test, y_pred),
    "roc_auc": roc_auc_score(y_test, y_prob)
}

print("Accuracy:", metrics["accuracy"])
print("F1-score:", metrics["f1"])
print("ROC-AUC:", metrics["roc_auc"])


# 9. Tạo thư mục artifacts
ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)


# 10. Đóng gói pipeline và metadata
bundle = {
    "pipeline": pipe,
    "numeric": NUMERIC,
    "categorical": CATEGORICAL,
    "metrics": metrics,
}


# 11. Lưu model.pkl
out_path = ARTIFACTS / "model.pkl"
joblib.dump(bundle, out_path)


# 12. Lưu metrics.json
(ARTIFACTS / "metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

print("Huấn luyện thành công!")
print("Đã lưu model.pkl và metrics.json!")
