"""Feature engineering untuk Kasus 6: prediksi negara asal mobil (Origin)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "Origin"
DATA_PATH = "dataset/kasus06_cars.csv"

# Typo / alias merek yang ditemukan saat audit data -> nama baku
BRAND_FIX = {
    "vw": "volkswagen", "vokswagen": "volkswagen",
    "chevy": "chevrolet", "chevroelt": "chevrolet",
    "maxda": "mazda", "toyouta": "toyota",
    "mercedes": "mercedes-benz",
}

NUM_BASE = ["Miles_per_Gallon", "Cylinders", "Displacement", "Horsepower",
            "Weight_in_lbs", "Acceleration"]
NUM_ENGINEERED = ["Model_Year", "Power_to_Weight", "Displacement_per_Cylinder",
                  "Horsepower_missing", "MPG_missing"]
NUM_FEATURES = NUM_BASE + NUM_ENGINEERED
# Kolom mentah yang diterima pipeline (tanpa Name & Origin)
RAW_COLUMNS = NUM_BASE + ["Year"]


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def audit_data(df):
    """Ringkasan audit: duplikat, missing, tipe, nilai tidak wajar."""
    rep = {
        "n_baris": len(df),
        "duplikat": int(df.duplicated().sum()),
        "missing": df.isna().sum()[lambda s: s > 0].to_dict(),
        "tipe": df.dtypes.astype(str).to_dict(),
        "nilai_tak_wajar": {
            c: int((df[c] <= 0).sum()) for c in NUM_BASE if (df[c] <= 0).any()
        },
        "distribusi_target": df[TARGET].value_counts().to_dict(),
    }
    return rep


def extract_brand(name):
    """Ambil kata pertama Name sebagai merek, lalu baku-kan typo."""
    brand = str(name).strip().lower().split(" ")[0]
    return BRAND_FIX.get(brand, brand)


def add_features(X):
    """Transformasi per-baris (tanpa statistik dari data) -> aman dipanggil sebelum split.

    Imputasi dan scaling TIDAK dilakukan di sini, melainkan di dalam pipeline
    agar statistiknya hanya dihitung dari data train.
    """
    X = X.copy()
    X["Model_Year"] = pd.to_datetime(X["Year"], errors="coerce").dt.year
    X["Horsepower_missing"] = X["Horsepower"].isna().astype(int)
    X["MPG_missing"] = X["Miles_per_Gallon"].isna().astype(int)
    X["Power_to_Weight"] = X["Horsepower"] / X["Weight_in_lbs"] * 1000  # HP per 1000 lb
    X["Displacement_per_Cylinder"] = X["Displacement"] / X["Cylinders"]
    if "Name" in X.columns:  # hanya dipakai pada eksperimen ablasi
        X["Brand"] = X["Name"].map(extract_brand)
    return X


def build_preprocessor(use_brand=False):
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    transformers = [("num", num, NUM_FEATURES)]
    if use_brand:
        transformers.append(("brand", OneHotEncoder(handle_unknown="ignore"), ["Brand"]))
    return ColumnTransformer(transformers, remainder="drop")


def make_pipeline(model, use_brand=False):
    return Pipeline([
        ("fe", FunctionTransformer(add_features, validate=False)),
        ("prep", build_preprocessor(use_brand)),
        ("clf", model),
    ])
