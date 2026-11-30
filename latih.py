"""Pelatihan, evaluasi, dan penyimpanan model Kasus 6 (Origin mobil)."""
import json
import os

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier

import fitur

SEED = 42
MODEL_PATH = "models/cars_origin_pipeline.joblib"


def main():
    df = fitur.load_data()
    print("=== AUDIT DATA ===")
    print(json.dumps(fitur.audit_data(df), indent=2, default=str))

    # Buang duplikat (jika ada) lalu pisahkan X dan y
    df = df.drop_duplicates().reset_index(drop=True)
    y = df[fitur.TARGET]
    X = df.drop(columns=[fitur.TARGET])

    # 1) SPLIT DULU, sebelum imputasi / scaling / encoding
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=7),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"f1_macro": "f1_macro", "accuracy": "accuracy"}

    # 2) PEMILIHAN MODEL: cross-validation pada data train saja
    print("\n=== CROSS-VALIDATION (train, 5-fold) ===")
    cv_results = {}
    for name, m in models.items():
        res = cross_validate(fitur.make_pipeline(m), X_train, y_train, cv=cv, scoring=scoring)
        cv_results[name] = {
            "f1_macro_mean": float(res["test_f1_macro"].mean()),
            "f1_macro_std": float(res["test_f1_macro"].std()),
            "accuracy_mean": float(res["test_accuracy"].mean()),
        }
        print(f"{name:22s} F1-macro={cv_results[name]['f1_macro_mean']:.3f} "
              f"(+/-{cv_results[name]['f1_macro_std']:.3f})  acc={cv_results[name]['accuracy_mean']:.3f}")
    best_name = max(cv_results, key=lambda k: cv_results[k]["f1_macro_mean"])
    print("Model terpilih:", best_name)

    # Ablasi fitur merek (juga hanya dengan CV di train)
    brand_res = cross_validate(fitur.make_pipeline(clone(models[best_name]), use_brand=True),
                               X_train, y_train, cv=cv, scoring=scoring)
    brand_ablation = {
        "tanpa_merek_f1": cv_results[best_name]["f1_macro_mean"],
        "dengan_merek_f1": float(brand_res["test_f1_macro"].mean()),
    }
    print("Ablasi merek:", brand_ablation)

    # 3) Latih final di seluruh train, evaluasi test SATU kali
    final = fitur.make_pipeline(clone(models[best_name]))
    final.fit(X_train, y_train)
    pred = final.predict(X_test)
    classes = list(final.classes_)
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
        "f1_weighted": float(f1_score(y_test, pred, average="weighted")),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=classes).tolist(),
        "report": classification_report(y_test, pred, output_dict=True, zero_division=0),
    }
    print("\n=== EVALUASI TEST (sekali) ===")
    print(classification_report(y_test, pred, zero_division=0))
    print("Confusion matrix", classes, "\n", np.array(metrics["confusion_matrix"]))

    # Info rentang input untuk aplikasi Streamlit
    ranges = {c: [float(X_train[c].min()), float(X_train[c].max()),
                  float(X_train[c].median())] for c in fitur.NUM_BASE}
    years = fitur.add_features(X_train)["Model_Year"]
    ranges["Model_Year"] = [int(years.min()), int(years.max()), int(years.median())]

    # 4) Simpan pipeline + metadata
    os.makedirs("models", exist_ok=True)
    joblib.dump({
        "pipeline": final,
        "classes": classes,
        "raw_columns": fitur.RAW_COLUMNS,
        "model_name": best_name,
        "metrics": metrics,
        "cv_results": cv_results,
        "brand_ablation": brand_ablation,
        "ranges": ranges,
        "n_train": len(X_train), "n_test": len(X_test),
    }, MODEL_PATH)
    print("Tersimpan:", MODEL_PATH)


if __name__ == "__main__":
    main()
