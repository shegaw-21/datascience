"""Convenience script to run the full data preparation pipeline."""
from src.initial_assessment import main as run_assessment
from src.data_cleaning import run_cleaning_pipeline


def main():
    print('1) Running initial assessment...')
    run_assessment()
    print('2) Running cleaning pipeline...')
    cleaned = run_cleaning_pipeline()
    print('Cleaning completed. Clean file saved to data/diabetes_cleaned.csv')


if __name__ == '__main__':
    main()
