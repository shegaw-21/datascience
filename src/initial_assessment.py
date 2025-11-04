"""Initial data assessment: exploratory checks and report generation.

This script loads the dataset, prints summary information, computes zero counts for
physiological features where zeros are impossible, visualizes missingness (using missingno),
and writes a markdown report to `reports/initial_data_assessment.md`.
"""
from pathlib import Path
import pandas as pd
import missingno as msno
import matplotlib.pyplot as plt
from src.data_collection import load_data


REPORTS_DIR = Path('reports')
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


IMPLAUSIBLE_ZERO_COLS = ['Glucose', 'Diastolic_BP', 'Skin_Fold', 'Serum_Insulin', 'BMI']


def zero_counts(df: pd.DataFrame) -> pd.Series:
    return (df[IMPLAUSIBLE_ZERO_COLS] == 0).sum()


def missing_percentage(df: pd.DataFrame) -> pd.Series:
    return df.isna().mean() * 100


def save_missing_matrix(df: pd.DataFrame, out_path: Path):
    plt.figure(figsize=(10, 6))
    msno.matrix(df, fontsize=12)
    plt.title('Missingness matrix')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def generate_report(df: pd.DataFrame, out_md: Path):
    with out_md.open('w', encoding='utf-8') as f:
        f.write('# Initial Data Assessment\n\n')
        f.write('## Shape\n')
        f.write(f'- Rows: {df.shape[0]}\n')
        f.write(f'- Columns: {df.shape[1]}\n\n')

        f.write('## Column types\n')
        f.write(df.dtypes.to_string())
        f.write('\n\n')

        f.write('## Descriptive statistics\n')
        f.write(df.describe().to_string())
        f.write('\n\n')

        f.write('## Zero counts for biologically implausible features\n')
        zc = zero_counts(df)
        for col, val in zc.items():
            f.write(f'- {col}: {val} zeros\n')
        f.write('\n')

        f.write('## Missing percentage per column\n')
        mp = missing_percentage(df)
        for col, pct in mp.items():
            f.write(f'- {col}: {pct:.2f}%\n')
        f.write('\n')

        f.write('## Notes and next steps\n')
        f.write('- Replace biologically impossible zeros with NaN for the features listed above.\n')
        f.write('- Visualize missingness patterns (see `reports/missing_matrix.png`).\n')
        f.write('- Consider median/KNN imputation and IQR-based outlier handling.\n')


def main():
    df = load_data()
    out_md = REPORTS_DIR / 'initial_data_assessment.md'
    img_path = REPORTS_DIR / 'missing_matrix.png'
    try:
        save_missing_matrix(df, img_path)
    except Exception as e:
        print('Warning: failed to save missingness matrix:', e)
    generate_report(df, out_md)
    print('Initial assessment written to', out_md)


if __name__ == '__main__':
    main()
