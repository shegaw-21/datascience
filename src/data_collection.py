"""Data loading utilities for Diabetes Prediction Data Preparation Project.

Usage:
    from src.data_collection import load_data
    df = load_data('data/Diabetes Missing Data.csv')
"""
from pathlib import Path
import pandas as pd


def load_data(path: str = 'data/DiabetesMissingData.csv') -> pd.DataFrame:
    """Load the diabetes CSV into a pandas DataFrame.

    Assumption: CSV uses comma separator and includes header row matching described features.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found at: {p.resolve()}")
    df = pd.read_csv(p)
    return df


if __name__ == '__main__':
    df = load_data()
    print(df.shape)
    print(df.head())
