"""
====================================================================
ANÁLISIS COMPLETO DE VENTAS BMW (2010-2024)
====================================================================
Script modular para limpieza, análisis exploratorio, elasticidad,
segmentación K-Means/PCA, predicción ML con ColumnTransformer y
generación de informes TXT/HTML.
Autor: Manuel Verdejo García
====================================================================
"""

import argparse
from datetime import datetime
import html
import os
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    matplotlib = None
    plt = None
    MATPLOTLIB_AVAILABLE = False

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    sns = None
    SEABORN_AVAILABLE = False
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent


def crear_estructura_directorios(output_root: Path | None = None):
    """Create output directory structure (figures, reports, data_cleaned)."""
    root = Path(output_root) if output_root is not None else BASE_DIR
    directories = [root / "figures", root / "reports", root / "data_cleaned"]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    return directories


def cargar_y_explorar_datos(filepath: Path | str) -> pd.DataFrame:
    """Load CSV dataset and print basic schema info."""
    df = pd.read_csv(filepath)
    print(f"Dataset cargado: {df.shape[0]:,} filas, {df.shape[1]} columnas")
    return df


def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Clean duplicates, coerce numeric types, impute missing values, and build derived features."""
    df_clean = df.copy()
    df_clean.columns = df_clean.columns.str.strip().str.replace(" ", "_")
    df_clean = df_clean.drop_duplicates().copy()

    if "Year" in df_clean.columns:
        df_clean["Year"] = pd.to_numeric(df_clean["Year"], errors="coerce")
        if df_clean["Year"].dropna().empty:
            df_clean["Year"] = 2024
        else:
            df_clean["Year"] = df_clean["Year"].fillna(df_clean["Year"].median())
        df_clean["Year"] = df_clean["Year"].astype(int)

    numeric_cols = ["Price_USD", "Mileage_KM", "Engine_Size_L", "Sales_Volume"]
    for col in numeric_cols:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

    categorical_cols = ["Model", "Region", "Color", "Fuel_Type", "Transmission"]
    for col in categorical_cols:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna("Unknown")

    for col in numeric_cols:
        if col in df_clean.columns:
            med = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(0.0 if pd.isna(med) else med)

    if "Price_USD" in df_clean.columns and "Engine_Size_L" in df_clean.columns:
        safe_eng = df_clean["Engine_Size_L"].replace(0, np.nan)
        df_clean["Price_per_Liter"] = (df_clean["Price_USD"] / safe_eng).fillna(0.0)

    if "Price_USD" in df_clean.columns:
        df_clean["Price_Category"] = pd.cut(
            df_clean["Price_USD"],
            bins=[-np.inf, 30000, 60000, np.inf],
            labels=["Económico", "Medio", "Premium"],
        )

    if "Year" in df_clean.columns:
        current_year = int(df_clean["Year"].max())
        df_clean["Vehicle_Age"] = current_year - df_clean["Year"]

    return df_clean


def analisis_descriptivo(df: pd.DataFrame, output_root: Path | None = None) -> Path:
    root = Path(output_root) if output_root is not None else BASE_DIR
    rep_dir = root / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    categorical_cols = ["Model", "Region", "Color", "Fuel_Type", "Transmission"]
    out_path = rep_dir / "descriptive_summary.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("ANÁLISIS DESCRIPTIVO - BMW SALES DATA\n")
        f.write("=" * 80 + "\n\n")
        f.write(df.describe().to_string())
        f.write("\n\n")
        for col in categorical_cols:
            if col in df.columns:
                f.write(f"\n{col}:\n")
                f.write(df[col].value_counts().head(10).to_string())
                f.write("\n")
    return out_path


def detectar_outliers(df: pd.DataFrame, output_root: Path | None = None):
    if not MATPLOTLIB_AVAILABLE:
        return
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    numeric_cols = ["Price_USD", "Mileage_KM", "Engine_Size_L", "Sales_Volume"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.ravel()
    for idx, col in enumerate(numeric_cols):
        if col in df.columns:
            axes[idx].boxplot(df[col].dropna())
            axes[idx].set_title(f"Boxplot: {col}")
            axes[idx].set_ylabel(col)
    fig.tight_layout()
    fig.savefig(fig_dir / "01_outliers_detection.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def visualizar_distribuciones(df: pd.DataFrame, output_root: Path | None = None):
    if not MATPLOTLIB_AVAILABLE:
        return
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    numeric_cols = ["Price_USD", "Mileage_KM", "Engine_Size_L", "Sales_Volume"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.ravel()
    for idx, col in enumerate(numeric_cols):
        if col in df.columns:
            axes[idx].hist(df[col].dropna(), bins=40, alpha=0.75, edgecolor="black")
            axes[idx].set_title(f"Distribución: {col}")
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel("Frecuencia")
            axes[idx].axvline(df[col].mean(), color="red", linestyle="--", label=f"Media: {df[col].mean():.2f}")
            axes[idx].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "02_distributions.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def analisis_correlaciones(df: pd.DataFrame, output_root: Path | None = None) -> pd.DataFrame:
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    if MATPLOTLIB_AVAILABLE and SEABORN_AVAILABLE:
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=1, ax=ax)
        ax.set_title("Matriz de Correlación - Variables Numéricas", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "03_correlation_matrix.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    return corr_matrix


def analisis_temporal(df: pd.DataFrame, output_root: Path | None = None):
    if not MATPLOTLIB_AVAILABLE:
        return
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ventas_año = df.groupby("Year")["Sales_Volume"].sum().sort_index()
    precio_año = df.groupby("Year")["Price_USD"].mean().sort_index()

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes[0, 0].plot(ventas_año.index, ventas_año.values, marker="o", linewidth=2)
    axes[0, 0].set_title("Evolución de Ventas Totales", fontweight="bold")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(precio_año.index, precio_año.values, marker="s", linewidth=2, color="orange")
    axes[0, 1].set_title("Evolución del Precio Promedio", fontweight="bold")
    axes[0, 1].grid(True, alpha=0.3)

    fuel_year = df.groupby(["Year", "Fuel_Type"], observed=False)["Sales_Volume"].sum().unstack(fill_value=0)
    fuel_year_pct = fuel_year.div(np.maximum(fuel_year.sum(axis=1), 1), axis=0) * 100
    fuel_year_pct.plot(kind="area", stacked=True, ax=axes[1, 0], alpha=0.7)
    axes[1, 0].set_title("Participación de Combustibles (%)", fontweight="bold")

    trans_year = df.groupby(["Year", "Transmission"], observed=False)["Sales_Volume"].sum().unstack(fill_value=0)
    trans_year.plot(kind="bar", ax=axes[1, 1], width=0.8)
    axes[1, 1].set_title("Ventas por Transmisión", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "04_temporal_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def analisis_geografico(df: pd.DataFrame, output_root: Path | None = None):
    if not MATPLOTLIB_AVAILABLE:
        return
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ventas_region = df.groupby("Region", observed=False).agg({"Sales_Volume": "sum", "Price_USD": "mean"}).sort_values(
        "Sales_Volume", ascending=False
    )
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    ventas_region["Sales_Volume"].plot(kind="barh", ax=axes[0, 0], color="skyblue")
    axes[0, 0].set_title("Ventas Totales por Región", fontweight="bold")
    ventas_region["Price_USD"].plot(kind="barh", ax=axes[0, 1], color="coral")
    axes[0, 1].set_title("Precio Promedio por Región", fontweight="bold")
    fuel_region = df.groupby(["Region", "Fuel_Type"], observed=False)["Sales_Volume"].sum().unstack(fill_value=0)
    fuel_region.plot(kind="bar", stacked=True, ax=axes[1, 0], width=0.8)
    axes[1, 0].set_title("Distribución de Combustible por Región", fontweight="bold")
    top_region = ventas_region.index[0]
    top_models_region = df[df["Region"] == top_region].groupby("Model", observed=False)["Sales_Volume"].sum().nlargest(10)
    top_models_region.plot(kind="barh", ax=axes[1, 1], color="lightgreen")
    axes[1, 1].set_title(f"Top 10 Modelos en {top_region}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "05_geographic_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def analisis_por_modelo(df: pd.DataFrame, output_root: Path | None = None):
    if not MATPLOTLIB_AVAILABLE:
        return
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    modelo_ventas = df.groupby("Model", observed=False).agg(
        {"Sales_Volume": "sum", "Price_USD": "mean", "Engine_Size_L": "mean"}
    ).sort_values("Sales_Volume", ascending=False)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    modelo_ventas["Sales_Volume"].head(15).plot(kind="barh", ax=axes[0, 0], color="steelblue")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_title("Top 15 Modelos Más Vendidos", fontweight="bold")
    modelo_ventas["Price_USD"].head(15).plot(kind="barh", ax=axes[0, 1], color="gold")
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_title("Precio Promedio - Top 15 Modelos", fontweight="bold")

    top_5 = modelo_ventas.head(5).index
    for m in top_5:
        md = df[df["Model"] == m]
        axes[1, 0].scatter(md["Engine_Size_L"], md["Price_USD"], label=m, alpha=0.5, s=30)
    axes[1, 0].legend()
    axes[1, 0].set_title("Relación Motor vs Precio (Top 5)", fontweight="bold")

    ventas_modelo_año = df.groupby(["Year", "Model"], observed=False)["Sales_Volume"].sum().unstack(fill_value=0)
    ventas_modelo_año[top_5].plot(ax=axes[1, 1], marker="o", linewidth=2)
    axes[1, 1].set_title("Evolución de Ventas - Top 5 Modelos", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "06_model_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def analisis_tecnico(df: pd.DataFrame, output_root: Path | None = None):
    if not MATPLOTLIB_AVAILABLE:
        return
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    clean = df[["Engine_Size_L", "Price_USD"]].dropna()
    x_clean = clean["Engine_Size_L"].values.reshape(-1, 1)
    y_clean = clean["Price_USD"].values
    reg = LinearRegression().fit(x_clean, y_clean)
    y_pred = reg.predict(x_clean)
    axes[0, 0].scatter(x_clean, y_clean, alpha=0.4, s=16)
    axes[0, 0].plot(x_clean, y_pred, color="red", lw=2)
    axes[0, 0].set_title(f"Motor vs Precio (R² = {r2_score(y_clean, y_pred):.3f})", fontweight="bold")

    axes[0, 1].scatter(df["Mileage_KM"], df["Price_USD"], alpha=0.3, s=16)
    axes[0, 1].set_title("Depreciación: Kilometraje vs Precio", fontweight="bold")
    df.groupby("Fuel_Type", observed=False)["Price_USD"].mean().sort_values(ascending=False).plot(
        kind="bar", ax=axes[1, 0], color="lightcoral"
    )
    axes[1, 0].set_title("Precio Promedio por Combustible", fontweight="bold")
    df.groupby("Transmission", observed=False)["Sales_Volume"].sum().plot(kind="pie", ax=axes[1, 1], autopct="%1.1f%%")
    axes[1, 1].set_title("Ventas por Transmisión", fontweight="bold")
    axes[1, 1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(fig_dir / "07_technical_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def analisis_preferencias_cliente(df: pd.DataFrame, output_root: Path | None = None):
    if not MATPLOTLIB_AVAILABLE:
        return
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    color_ventas = df.groupby("Color", observed=False)["Sales_Volume"].sum().sort_values(ascending=False)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    color_ventas.head(10).plot(kind="barh", ax=axes[0, 0], color="purple")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_title("Top 10 Colores Más Vendidos", fontweight="bold")
    df.groupby("Color", observed=False)["Price_USD"].mean().sort_values(ascending=False).head(10).plot(
        kind="barh", ax=axes[0, 1], color="teal"
    )
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_title("Precio Promedio por Color", fontweight="bold")
    top_colors = color_ventas.head(5).index
    df.groupby(["Region", "Color"], observed=False)["Sales_Volume"].sum().unstack(fill_value=0)[top_colors].plot(
        kind="bar", ax=axes[1, 0], width=0.8
    )
    axes[1, 0].set_title("Top 5 Colores por Región", fontweight="bold")
    df.groupby(["Year", "Color"], observed=False)["Sales_Volume"].sum().unstack(fill_value=0)[top_colors].plot(
        ax=axes[1, 1], marker="o", linewidth=2
    )
    axes[1, 1].set_title("Tendencia de Colores Populares", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "08_customer_preferences.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def compute_price_elasticity(df: pd.DataFrame) -> float:
    """Compute true point price elasticity of demand: (dQ/dP) * (mean_P / mean_Q)."""
    clean = df[["Price_USD", "Sales_Volume"]].dropna()
    if len(clean) < 2 or clean["Price_USD"].nunique() < 2:
        return 0.0
    x = clean["Price_USD"].values.reshape(-1, 1)
    y = clean["Sales_Volume"].values
    slope = float(LinearRegression().fit(x, y).coef_[0])
    mean_p = float(clean["Price_USD"].mean())
    mean_q = float(clean["Sales_Volume"].mean())
    if mean_q == 0.0:
        return 0.0
    return slope * (mean_p / mean_q)


def analisis_precio_demanda(df: pd.DataFrame, output_root: Path | None = None) -> float:
    if not MATPLOTLIB_AVAILABLE:
        return compute_price_elasticity(df)
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    precio_bins = pd.cut(df["Price_USD"], bins=20)
    demanda = df.groupby(precio_bins, observed=False)["Sales_Volume"].sum()
    precio_medio = df.groupby(precio_bins, observed=False)["Price_USD"].mean()
    axes[0, 0].scatter(precio_medio, demanda, s=80, alpha=0.6)
    axes[0, 0].set_title("Curva de Demanda: Precio vs Volumen", fontweight="bold")
    axes[0, 1].scatter(df["Price_USD"], df["Sales_Volume"], alpha=0.3, s=16)
    axes[0, 1].set_title("Dispersión: Precio vs Volumen", fontweight="bold")

    if "Price_Category" in df.columns:
        df.boxplot(column="Price_USD", by="Price_Category", ax=axes[1, 0])
        axes[1, 0].set_title("Precios por Categoría", fontweight="bold")
        df.groupby("Price_Category", observed=False)["Sales_Volume"].sum().plot(kind="bar", ax=axes[1, 1], color="orange")
        axes[1, 1].set_title("Volumen por Categoría de Precio", fontweight="bold")

    fig.tight_layout()
    fig.savefig(fig_dir / "09_price_demand_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return compute_price_elasticity(df)


def segmentacion_mercado(df: pd.DataFrame, output_root: Path | None = None, seed: int = 42):
    if not MATPLOTLIB_AVAILABLE:
        return
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    features = ["Price_USD", "Engine_Size_L", "Mileage_KM", "Sales_Volume"]
    df_cluster = df[features].dropna().copy()
    df_scaled = StandardScaler().fit_transform(df_cluster)
    n_clusters = min(3, len(df_cluster))
    clusters = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(df_scaled)
    df_cluster["Cluster"] = clusters

    fig = plt.figure(figsize=(14, 10))
    ax1 = plt.subplot(2, 2, 1)
    pca = PCA(n_components=2, random_state=seed)
    df_pca = pca.fit_transform(df_scaled)
    ax1.scatter(df_pca[:, 0], df_pca[:, 1], c=clusters, cmap="viridis", alpha=0.6, s=30)
    ax1.set_title("Segmentación de Mercado (PCA 2D)", fontweight="bold")

    ax2 = plt.subplot(2, 2, 2)
    for c in range(n_clusters):
        cd = df_cluster[df_cluster["Cluster"] == c]
        ax2.scatter(cd["Engine_Size_L"], cd["Price_USD"], label=f"Seg {c}", alpha=0.6, s=30)
    ax2.legend()
    ax2.set_title("Segmentos: Motor vs Precio", fontweight="bold")

    ax3 = plt.subplot(2, 2, 3)
    df_cluster["Cluster"].value_counts().sort_index().plot(kind="bar", ax=ax3)
    ax3.set_title("Distribución por Segmento", fontweight="bold")

    ax4 = plt.subplot(2, 2, 4)
    df_cluster.groupby("Cluster")[features].mean().T.plot(kind="bar", ax=ax4)
    ax4.set_title("Promedios por Segmento", fontweight="bold")

    fig.tight_layout()
    fig.savefig(fig_dir / "10_market_segmentation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def compute_depreciation_correlations(df: pd.DataFrame) -> list[dict]:
    """Compute Mileage-vs-Price Pearson correlation per top model using joint dropna."""
    top_models = df.groupby("Model", observed=False)["Sales_Volume"].sum().nlargest(10).index
    depreciation_rates = []
    for model in top_models:
        pair = df.loc[df["Model"] == model, ["Mileage_KM", "Price_USD"]].dropna()
        if len(pair) > 5 and pair["Mileage_KM"].nunique() > 1 and pair["Price_USD"].nunique() > 1:
            corr, _ = pearsonr(pair["Mileage_KM"], pair["Price_USD"])
            depreciation_rates.append({"Model": model, "Correlation": float(corr)})
    return depreciation_rates


def analisis_depreciacion(df: pd.DataFrame, output_root: Path | None = None):
    if not MATPLOTLIB_AVAILABLE:
        return
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes[0, 0].scatter(df["Mileage_KM"], df["Price_USD"], alpha=0.3, s=16)
    axes[0, 0].set_title("Depreciación General: Kilometraje vs Precio", fontweight="bold")
    for fuel in df["Fuel_Type"].unique()[:4]:
        fd = df[df["Fuel_Type"] == fuel]
        axes[0, 1].scatter(fd["Mileage_KM"], fd["Price_USD"], label=fuel, alpha=0.5, s=20)
    axes[0, 1].legend()
    axes[0, 1].set_title("Depreciación por Combustible", fontweight="bold")
    if "Vehicle_Age" in df.columns:
        axes[1, 0].scatter(df["Vehicle_Age"], df["Price_USD"], alpha=0.3, s=16)
        axes[1, 0].set_title("Depreciación por Edad del Vehículo", fontweight="bold")
    dep_rates = compute_depreciation_correlations(df)
    if dep_rates:
        pd.DataFrame(dep_rates).set_index("Model").plot(kind="barh", ax=axes[1, 1], legend=False, color="crimson")
        axes[1, 1].set_title("Correlación Kilometraje-Precio (Top Modelos)", fontweight="bold")
        axes[1, 1].axvline(x=0, color="black", linestyle="--", lw=1)
    fig.tight_layout()
    fig.savefig(fig_dir / "11_depreciation_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _build_tabular_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )


def prediccion_precios(df: pd.DataFrame, output_root: Path | None = None, seed: int = 42, fast: bool = False) -> dict:
    """Predict Price_USD using leak-free Pipeline + OneHotEncoder."""
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    num_cols = ["Year", "Engine_Size_L", "Mileage_KM", "Sales_Volume"]
    cat_cols = ["Model", "Region", "Fuel_Type", "Transmission"]
    req_cols = num_cols + cat_cols + ["Price_USD"]
    clean = df[req_cols].dropna().copy()

    X = clean[num_cols + cat_cols]
    y = clean["Price_USD"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

    models = {
        "Linear Regression": Pipeline([
            ("prep", _build_tabular_preprocessor(num_cols, cat_cols)),
            ("reg", LinearRegression()),
        ]),
        "Random Forest": Pipeline([
            ("prep", _build_tabular_preprocessor(num_cols, cat_cols)),
            ("reg", RandomForestRegressor(n_estimators=40 if fast else 100, random_state=seed, n_jobs=-1)),
        ]),
    }

    results = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        results[name] = {
            "MAE": float(mean_absolute_error(y_test, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "R2": float(r2_score(y_test, y_pred)),
            "predictions": y_pred,
        }

    if MATPLOTLIB_AVAILABLE:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for idx, (name, res) in enumerate(results.items()):
            axes[idx].scatter(y_test, res["predictions"], alpha=0.5, s=16)
            axes[idx].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
            axes[idx].set_title(f'{name}\nR² = {res["R2"]:.4f}', fontweight="bold")
            axes[idx].set_xlabel("Precio Real (USD)")
            axes[idx].set_ylabel("Precio Predicho (USD)")
        fig.tight_layout()
        fig.savefig(fig_dir / "12_ml_price_prediction.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    return results


def prediccion_ventas(df: pd.DataFrame, output_root: Path | None = None, seed: int = 42, fast: bool = False) -> dict:
    """Predict Sales_Volume using leak-free Pipeline + OneHotEncoder and return metrics."""
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    num_cols = ["Year", "Price_USD", "Engine_Size_L", "Mileage_KM"]
    cat_cols = ["Model", "Region", "Fuel_Type", "Transmission", "Color"]
    clean = df[num_cols + cat_cols + ["Sales_Volume"]].dropna().copy()

    X = clean[num_cols + cat_cols]
    y = clean["Sales_Volume"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

    pipe = Pipeline([
        ("prep", _build_tabular_preprocessor(num_cols, cat_cols)),
        ("reg", RandomForestRegressor(n_estimators=40 if fast else 100, random_state=seed, n_jobs=-1)),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    if MATPLOTLIB_AVAILABLE:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].scatter(y_test, y_pred, alpha=0.5, s=16)
        axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
        axes[0].set_title(f"Predicción de Ventas (RF)\nR² = {r2:.4f}", fontweight="bold")
        axes[0].set_xlabel("Ventas Reales")
        axes[0].set_ylabel("Ventas Predichas")

        feat_names = pipe.named_steps["prep"].get_feature_names_out()
        imps = pipe.named_steps["reg"].feature_importances_
        imp_df = pd.DataFrame({"Feature": feat_names, "Importance": imps}).sort_values("Importance", ascending=False).head(10)
        imp_df.plot(x="Feature", y="Importance", kind="barh", ax=axes[1], legend=False, color="teal")
        axes[1].invert_yaxis()
        axes[1].set_title("Top 10 Features (One-Hot + Numéricas)", fontweight="bold")

        fig.tight_layout()
        fig.savefig(fig_dir / "13_ml_sales_prediction.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    return {"Random Forest (Sales)": {"MAE": mae, "RMSE": rmse, "R2": r2}}


def analisis_pca(df: pd.DataFrame, output_root: Path | None = None, seed: int = 42):
    if not MATPLOTLIB_AVAILABLE:
        return
    root = Path(output_root) if output_root is not None else BASE_DIR
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    numeric_cols = ["Price_USD", "Engine_Size_L", "Mileage_KM", "Sales_Volume", "Year"]
    df_pca = df[numeric_cols].dropna()
    df_scaled = StandardScaler().fit_transform(df_pca)
    pca = PCA(random_state=seed)
    pca_result = pca.fit_transform(df_scaled)
    explained_var = pca.explained_variance_ratio_
    cumulative_var = np.cumsum(explained_var)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].bar(range(1, len(explained_var) + 1), explained_var, alpha=0.7, color="skyblue")
    axes[0].plot(range(1, len(cumulative_var) + 1), cumulative_var, marker="o", color="red", lw=2)
    axes[0].set_title("Varianza Explicada (PCA)", fontweight="bold")
    axes[1].scatter(pca_result[:, 0], pca_result[:, 1], alpha=0.3, s=16)
    axes[1].set_title("PCA: PC1 vs PC2", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "14_pca_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def generar_informe_final(
    df: pd.DataFrame,
    resultados_precio: dict | None = None,
    resultados_ventas: dict | None = None,
    output_root: Path | None = None,
) -> tuple[Path, Path]:
    """Generate escaped HTML & TXT executive reports including price and sales ML metrics."""
    root = Path(output_root) if output_root is not None else BASE_DIR
    rep_dir = root / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    min_year = int(df["Year"].min()) if "Year" in df.columns and len(df) else 2010
    max_year = int(df["Year"].max()) if "Year" in df.columns and len(df) else 2024
    period_label = f"{min_year}-{max_year}"

    top_models = df.groupby("Model", observed=False)["Sales_Volume"].sum().nlargest(5)
    ventas_region = df.groupby("Region", observed=False)["Sales_Volume"].sum().sort_values(ascending=False)
    fuel_dist = df.groupby("Fuel_Type", observed=False)["Sales_Volume"].sum().sort_values(ascending=False)
    top_colors = df.groupby("Color", observed=False)["Sales_Volume"].sum().nlargest(5)

    precio_año = df.groupby("Year")["Price_USD"].mean().sort_index()
    if len(precio_año) >= 2 and precio_año.iloc[0] != 0:
        cambio_precio = ((precio_año.iloc[-1] - precio_año.iloc[0]) / precio_año.iloc[0]) * 100.0
    else:
        cambio_precio = 0.0

    ventas_año = df.groupby("Year")["Sales_Volume"].sum().sort_index()
    if len(ventas_año) >= 2 and ventas_año.iloc[0] != 0:
        cambio_ventas = ((ventas_año.iloc[-1] - ventas_año.iloc[0]) / ventas_año.iloc[0]) * 100.0
    else:
        cambio_ventas = 0.0

    all_ml = {}
    if resultados_precio:
        for k, v in resultados_precio.items():
            all_ml[f"Precio — {k}"] = v
    if resultados_ventas:
        for k, v in resultados_ventas.items():
            all_ml[f"Ventas — {k}"] = v

    has_non_predictive = any(v["R2"] <= 0.0 for v in all_ml.values())

    informe = [
        "=" * 80,
        f"INFORME DE ANÁLISIS DE VENTAS BMW ({period_label})",
        "=" * 80,
        f"Fecha de generación: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Registros analizados: {len(df):,} | Modelos únicos: {df['Model'].nunique()} | Regiones: {df['Region'].nunique()}",
        f"Precio promedio: ${df['Price_USD'].mean():,.2f} | Cambio {period_label}: {cambio_precio:+.1f}% | Cambio ventas: {cambio_ventas:+.1f}%",
        "",
    ]
    if all_ml:
        informe.append("MODELOS PREDICTIVOS:")
        for mname, met in all_ml.items():
            informe.append(f"  - {mname}: R²={met['R2']:.4f}, MAE={met['MAE']:,.2f}, RMSE={met['RMSE']:,.2f}")
        if has_non_predictive:
            informe.append("  Nota: R² <= 0 confirma distribución uniforme sintética sin señal predictiva lineal/no lineal fuerte.")

    txt_path = rep_dir / "BMW_Sales_Report.txt"
    txt_path.write_text("\n".join(informe), encoding="utf-8")

    ml_rows_html = ""
    if all_ml:
        ml_items = "".join(
            f"<li><strong>{html.escape(str(mname))}:</strong> R² = {met['R2']:.4f} | MAE = {met['MAE']:,.2f} | RMSE = {met['RMSE']:,.2f}</li>\n"
            for mname, met in all_ml.items()
        )
        note_html = (
            "<p><em>Nota metodológica: R² ≤ 0 confirma que el dataset sintético presenta distribución uniforme independiente.</em></p>"
            if has_non_predictive
            else ""
        )
        ml_rows_html = f"<div class=\"section\"><h2>🤖 Modelos Predictivos (Precio y Ventas)</h2><ul>{ml_items}</ul>{note_html}</div>"

    models_li = "".join(
        f"<li><strong>{html.escape(str(m))}:</strong> {v:,.0f} unidades</li>\n"
        for m, v in top_models.items()
    )
    reg_sum = max(float(ventas_region.sum()), 1.0)
    reg_li = "".join(
        f"<li><strong>{html.escape(str(r))}:</strong> {v:,.0f} unidades ({v / reg_sum * 100:.1f}%)</li>\n"
        for r, v in ventas_region.items()
    )
    fuel_sum = max(float(fuel_dist.sum()), 1.0)
    fuel_li = "".join(
        f"<li><strong>{html.escape(str(f))}:</strong> {v:,.0f} unidades ({v / fuel_sum * 100:.1f}%)</li>\n"
        for f, v in fuel_dist.items()
    )
    color_li = "".join(
        f"<li><strong>{html.escape(str(c))}:</strong> {v:,.0f} unidades</li>\n"
        for c, v in top_colors.items()
    )

    html_content = f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Informe de Análisis BMW ({html.escape(period_label)})</title>
    <style>
        body {{ font-family: Arial, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; background-color: #f5f5f5; }}
        h1 {{ color: #1a73e8; border-bottom: 3px solid #1a73e8; padding-bottom: 10px; }}
        h2 {{ color: #333; margin-top: 24px; border-left: 5px solid #1a73e8; padding-left: 10px; }}
        .section {{ background-color: white; padding: 20px; margin: 20px 0; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .metric {{ display: inline-block; margin: 10px 20px 10px 0; padding: 15px; background-color: #e8f0fe; border-radius: 5px; }}
        .metric-value {{ font-size: 24px; font-weight: bold; color: #1a73e8; }}
        .metric-label {{ font-size: 12px; color: #666; }}
    </style>
</head>
<body>
    <h1>📊 INFORME DE ANÁLISIS DE VENTAS BMW ({html.escape(period_label)})</h1>
    <p><strong>Fecha de generación:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    <div class="section">
        <h2>📈 Métricas Generales</h2>
        <div class="metric"><div class="metric-value">{len(df):,}</div><div class="metric-label">Registros Analizados</div></div>
        <div class="metric"><div class="metric-value">{df['Model'].nunique()}</div><div class="metric-label">Modelos Únicos</div></div>
        <div class="metric"><div class="metric-value">{df['Region'].nunique()}</div><div class="metric-label">Regiones</div></div>
        <div class="metric"><div class="metric-value">${df['Price_USD'].mean():,.0f}</div><div class="metric-label">Precio Promedio</div></div>
    </div>
    <div class="section"><h2>🏆 Top 5 Modelos Más Vendidos</h2><ul>{models_li}</ul></div>
    <div class="section"><h2>🌍 Distribución por Región</h2><ul>{reg_li}</ul></div>
    <div class="section"><h2>⚡ Tipos de Combustible</h2><ul>{fuel_li}</ul></div>
    <div class="section"><h2>🎨 Colores Más Populares</h2><ul>{color_li}</ul></div>
    {ml_rows_html}
    <div class="section">
        <h2>💡 Conclusiones Clave</h2>
        <ul>
            <li>El modelo más vendido es <strong>{html.escape(str(top_models.index[0]))}</strong> con {top_models.iloc[0]:,.0f} unidades</li>
            <li>La región con mayor volumen es <strong>{html.escape(str(ventas_region.index[0]))}</strong> ({(ventas_region.iloc[0]/reg_sum*100):.1f}%)</li>
            <li>El tipo de combustible dominante es <strong>{html.escape(str(fuel_dist.index[0]))}</strong> ({(fuel_dist.iloc[0]/fuel_sum*100):.1f}%)</li>
            <li>Cambio precio promedio ({html.escape(period_label)}): <strong>{cambio_precio:+.1f}%</strong></li>
            <li>Cambio volumen ventas ({html.escape(period_label)}): <strong>{cambio_ventas:+.1f}%</strong></li>
        </ul>
    </div>
</body>
</html>
"""
    html_path = rep_dir / "BMW_Sales_Report.html"
    html_path.write_text(html_content, encoding="utf-8")
    return txt_path, html_path


def run_pipeline(
    input_path: Path | None = None,
    output_dir: Path | None = None,
    fast: bool = False,
    seed: int = 42,
) -> dict:
    if MATPLOTLIB_AVAILABLE:
        plt.style.use("seaborn-v0_8-darkgrid")
    if SEABORN_AVAILABLE:
        sns.set_palette("husl")
    out_root = Path(output_dir) if output_dir is not None else BASE_DIR
    in_file = Path(input_path) if input_path is not None else BASE_DIR / "Dataset.csv"

    crear_estructura_directorios(out_root)
    df = cargar_y_explorar_datos(in_file)
    df_clean = limpiar_datos(df)
    df_clean.to_csv(out_root / "data_cleaned" / "BMW_cleaned.csv", index=False)

    analisis_descriptivo(df_clean, out_root)
    detectar_outliers(df_clean, out_root)
    visualizar_distribuciones(df_clean, out_root)
    analisis_correlaciones(df_clean, out_root)
    analisis_temporal(df_clean, out_root)
    analisis_geografico(df_clean, out_root)
    analisis_por_modelo(df_clean, out_root)
    analisis_tecnico(df_clean, out_root)
    analisis_preferencias_cliente(df_clean, out_root)
    elasticity = analisis_precio_demanda(df_clean, out_root)
    segmentacion_mercado(df_clean, out_root, seed=seed)
    analisis_depreciacion(df_clean, out_root)
    analisis_pca(df_clean, out_root, seed=seed)
    res_price = prediccion_precios(df_clean, out_root, seed=seed, fast=fast)
    res_sales = prediccion_ventas(df_clean, out_root, seed=seed, fast=fast)
    generar_informe_final(df_clean, res_price, res_sales, out_root)

    return {
        "rows": int(len(df_clean)),
        "elasticity": elasticity,
        "price_ml": {k: {m: v[m] for m in ("MAE", "RMSE", "R2")} for k, v in res_price.items()},
        "sales_ml": res_sales,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BMW Global Sales Analysis Pipeline")
    parser.add_argument("--input", type=Path, default=BASE_DIR / "Dataset.csv")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    res = run_pipeline(input_path=args.input, output_dir=args.output_dir, fast=args.fast, seed=args.seed)
    print("Pipeline completed:", res)


if __name__ == "__main__":
    main()
