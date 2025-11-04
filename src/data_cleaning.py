"""Cleaning utilities: replace impossible zeros, missing-value summaries, imputation, and outlier handling.

Functions are intentionally small and testable so they can be composed into a pipeline.
"""
from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer


IMPLAUSIBLE_ZERO_COLS = ['Glucose', 'Diastolic_BP', 'Skin_Fold', 'Serum_Insulin', 'BMI']


def replace_impossible_zeros(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    cols = columns or IMPLAUSIBLE_ZERO_COLS
    df = df.copy()
    for c in cols:
        if c in df.columns:
            # replace exact zeros with NaN (assume 0 means missing for physiological measures)
            df.loc[df[c] == 0, c] = np.nan
    return df


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    s = pd.DataFrame({
        'missing_count': df.isna().sum(),
        'missing_pct': df.isna().mean() * 100,
        'dtype': df.dtypes.astype(str)
    })
    return s.sort_values('missing_pct', ascending=False)


def impute_simple(df: pd.DataFrame, strategy: str = 'median', columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Impute specified numeric columns with a simple strategy (mean/median)."""
    df = df.copy()
    cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
    imp = SimpleImputer(strategy=strategy)
    df[cols] = imp.fit_transform(df[cols])
    return df


def impute_knn(df: pd.DataFrame, n_neighbors: int = 5, columns: Optional[List[str]] = None) -> pd.DataFrame:
    df = df.copy()
    cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
    imp = KNNImputer(n_neighbors=n_neighbors)
    df[cols] = imp.fit_transform(df[cols])
    return df


def detect_outliers_iqr(series: pd.Series, k: float = 1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return (series < lower) | (series > upper), lower, upper


def cap_outliers(df: pd.DataFrame, columns: Optional[List[str]] = None, k: float = 1.5) -> pd.DataFrame:
    df = df.copy()
    cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
    for c in cols:
        mask, lower, upper = detect_outliers_iqr(df[c].dropna(), k)
        # compute caps using non-NaN series
        q1 = df[c].quantile(0.25)
        q3 = df[c].quantile(0.75)
        iqr = q3 - q1
        lower_cap = q1 - k * iqr
        upper_cap = q3 + k * iqr
        df[c] = df[c].clip(lower=lower_cap, upper=upper_cap)
    return df


def run_cleaning_pipeline(input_path: str = 'data/Diabetes Missing Data.csv',
                          output_path: str = 'data/diabetes_cleaned.csv',
                          imputation: str = 'median') -> pd.DataFrame:
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f'Dataset not found at: {p.resolve()}')
    df = pd.read_csv(p)

    # 1) Replace impossible zeros
    df = replace_impossible_zeros(df)

    # 2) Impute missing values
    if imputation == 'knn':
        df = impute_knn(df)
    else:
        df = impute_simple(df, strategy=imputation)

    # 3) Cap outliers using IQR
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = cap_outliers(df, columns=numeric_cols)

    # save cleaned dataset
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == '__main__':
    print('Running cleaning pipeline (default: median imputation)')
    cleaned = run_cleaning_pipeline()
    print('Saved cleaned dataset with shape', cleaned.shape)
