"""Pengambilan dataset, preprocessing, dan pelatihan model untuk eksperimen Ames Housing."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


CSV_PATH = Path(__file__).resolve().parent / "data" / "ames_housing.csv"
FEATURES = [
    "GrLivArea", "LotArea", "OverallQual",
    "YearBuilt", "GarageCars", "TotalBsmtSF",
]
TARGET = "SalePrice"


def preprocess_data(df):
    """Pisahkan data dan siapkan fitur dengan serta tanpa standardisasi."""
    X = df[FEATURES]
    y = df[TARGET]
    if y.isna().any():
        raise ValueError("SalePrice kosong. Periksa target sebelum melanjutkan.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Pertahankan nama kolom dan indeks agar fitur tetap sejajar dengan target.
    imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
    train_imputed = imputer.fit_transform(X_train)
    test_imputed = imputer.transform(X_test)

    scaler = StandardScaler().set_output(transform="pandas")
    train_scaled = scaler.fit_transform(train_imputed)
    test_scaled = scaler.transform(test_imputed)

    return {
        "X_train_imputed": train_imputed, "X_test_imputed": test_imputed,
        "X_train_scaled": train_scaled, "X_test_scaled": test_scaled,
        "y_train": y_train, "y_test": y_test,
        "imputer": imputer, "scaler": scaler,
    }


def apply_pca(prepared):
    """Proyeksikan fitur hasil preprocess_data ke komponen dari data training."""
    pca = PCA(n_components=5).set_output(transform="pandas")
    train = pca.fit_transform(prepared["X_train_scaled"][FEATURES])
    test = pca.transform(prepared["X_test_scaled"][FEATURES])
    names = [f"PC{i + 1}" for i in range(pca.n_components_)]
    train.columns = names
    test.columns = names
    return {"pca": pca, "X_train_pca": train, "X_test_pca": test}


def train_models(prepared):
    """Latih tiga regresi dengan satu pembagian data dan target dalam USD."""
    projected = apply_pca(prepared)
    inputs = {
        "Linear Regression": (LinearRegression(), prepared["X_train_imputed"]),
        "Ridge Regression": (Ridge(alpha=100), prepared["X_train_scaled"]),
        "Ridge Regression + PCA": (Ridge(alpha=100), projected["X_train_pca"]),
    }
    models = {}
    for name, (model, features) in inputs.items():
        models[name] = model.fit(features, prepared["y_train"])

    return {
        "models": models, "imputer": prepared["imputer"],
        "scaler": prepared["scaler"], "pca": projected["pca"],
    }


def predict_prices(fitted, rows):
    """Prediksi rumah dari fitur asli menggunakan parameter training."""
    imputed = fitted["imputer"].transform(rows[FEATURES])
    scaled = fitted["scaler"].transform(imputed)
    projected = fitted["pca"].transform(scaled)
    models = fitted["models"]
    projected.columns = models["Ridge Regression + PCA"].feature_names_in_
    predictions = pd.DataFrame(index=rows.index)
    predictions["Linear Regression"] = models["Linear Regression"].predict(imputed)
    predictions["Ridge Regression"] = models["Ridge Regression"].predict(scaled)
    predictions["Ridge Regression + PCA"] = models["Ridge Regression + PCA"].predict(projected)
    return predictions


def evaluate_models(predictions):
    """Hitung metrik dari tabel harga aktual dan prediksi yang berindeks sama."""
    actual = predictions["Harga aktual"]
    scores = {}
    for name, predicted in predictions.drop(columns="Harga aktual").items():
        scores[name] = {
            "MAE (USD)": mean_absolute_error(actual, predicted),
            "RMSE (USD)": root_mean_squared_error(actual, predicted),
            "R²": r2_score(actual, predicted),
        }
    return pd.DataFrame.from_dict(scores, orient="index").rename_axis("Model")


def download_dataset():
    dataset = fetch_openml(name="house_prices", as_frame=True, version=1)
    df = dataset.frame
    if df.shape != (1460, 81):
        raise ValueError(f"Ukuran dataset tidak sesuai: {df.shape}")
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Kolom tidak ditemukan: {missing}")

    CSV_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(CSV_PATH, index=False)
    print(f"Dataset {df.shape} tersimpan di {CSV_PATH}")


if __name__ == "__main__":
    download_dataset()
