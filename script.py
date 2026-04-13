import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

train_file = "KDDTrain+.arff"
test_file = "KDDTest+.arff"

def load_arff_dataframe(file_path):
    columns = []
    data_start = None

    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue

        lower_line = line.lower()
        if lower_line.startswith("@attribute"):
            parts = line.split()
            if len(parts) >= 2:
                columns.append(parts[1].strip("'\""))
        elif lower_line.startswith("@data"):
            data_start = idx + 1
            break

    if data_start is None:
        raise ValueError(f"Bagian @data tidak ditemukan di {file_path}")

    df = pd.read_csv(
        file_path,
        skiprows=data_start,
        names=columns,
        comment="%",
        header=None,
    )

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip().str.strip("'\"")

    return df

df_train = load_arff_dataframe(train_file)
df_test = load_arff_dataframe(test_file)

print("Shape train:", df_train.shape)
print("Shape test :", df_test.shape)

target_col = df_train.columns[-1]
print("\nKolom target:", target_col)
print("Label unik train (contoh):", df_train[target_col].unique()[:10])
print("Label unik test  (contoh):", df_test[target_col].unique()[:10])

def to_binary_label(x):
    x = str(x).strip().lower()
    if x in ["normal", "normal."]:
        return "normal"
    return "attack"

df_train[target_col] = df_train[target_col].apply(to_binary_label)
df_test[target_col] = df_test[target_col].apply(to_binary_label)

X_train_df = df_train.drop(columns=[target_col]).copy()
y_train = df_train[target_col].copy()

X_test_df = df_test.drop(columns=[target_col]).copy()
y_test = df_test[target_col].copy()

feature_encoders = {}

for col in X_train_df.columns:
    if pd.api.types.is_object_dtype(X_train_df[col]) or pd.api.types.is_string_dtype(X_train_df[col]):
        le = LabelEncoder()
        combined_values = pd.concat(
            [X_train_df[col].astype(str), X_test_df[col].astype(str)],
            axis=0
        )
        le.fit(combined_values)
        X_train_df[col] = le.transform(X_train_df[col].astype(str))
        X_test_df[col] = le.transform(X_test_df[col].astype(str))
        feature_encoders[col] = le

label_encoder = LabelEncoder()
label_encoder.fit(pd.concat([y_train.astype(str), y_test.astype(str)], axis=0))

y_train = label_encoder.transform(y_train.astype(str))
y_test = label_encoder.transform(y_test.astype(str))

print("\nMapping label:")
for cls, idx in zip(label_encoder.classes_, range(len(label_encoder.classes_))):
    print(f"{cls} -> {idx}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_df)
X_test_scaled = scaler.transform(X_test_df)

k = min(20, X_train_df.shape[1])

selector = SelectKBest(score_func=mutual_info_classif, k=k)
X_train_selected = selector.fit_transform(X_train_scaled, y_train)
X_test_selected = selector.transform(X_test_scaled)

selected_features = X_train_df.columns[selector.get_support()]
print("\nFitur terpilih:")
print(selected_features.tolist())

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_selected, y_train)
y_pred_rf = rf_model.predict(X_test_selected)

print("\n=== HASIL RANDOM FOREST ===")
print("Accuracy :", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf, average="weighted"))
print("Recall   :", recall_score(y_test, y_pred_rf, average="weighted"))
print("F1-score :", f1_score(y_test, y_pred_rf, average="weighted"))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf, target_names=label_encoder.classes_))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
}

print("\n=== PERBANDINGAN MODEL ===")
for name, model in models.items():
    model.fit(X_train_selected, y_train)
    pred = model.predict(X_test_selected)

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, average="weighted")
    rec = recall_score(y_test, pred, average="weighted")
    f1 = f1_score(y_test, pred, average="weighted")

    print(f"\n{name}")
    print(f"Accuracy : {acc:.6f}")
    print(f"Precision: {prec:.6f}")
    print(f"Recall   : {rec:.6f}")
    print(f"F1-score : {f1:.6f}")

disp = ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix(y_test, y_pred_rf),
    display_labels=label_encoder.classes_
)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix - Random Forest")
plt.show()

y_prob = rf_model.predict_proba(X_test_selected)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.show()

importance = rf_model.feature_importances_
feature_names = selected_features

feat_imp = pd.Series(importance, index=feature_names).sort_values(ascending=False)

plt.figure(figsize=(10, 5))
feat_imp.plot(kind="bar")
plt.title("Feature Importance - Random Forest")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()
