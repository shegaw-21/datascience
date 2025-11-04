"""
Diabetes Prediction Data Preparation Pipeline
Complete implementation of all 5 phases

This script provides a reusable pipeline for diabetes data preprocessing
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno
from pathlib import Path
import warnings
from collections import Counter
import json

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("Warning: imbalanced-learn not installed. SMOTE will be skipped.")

warnings.filterwarnings('ignore')


class DiabetesDataPreparation:
    """Complete data preparation pipeline for diabetes prediction"""
    
    def __init__(self, data_path):
        """Initialize the pipeline with data path"""
        self.data_path = Path(data_path)
        self.df_original = None
        self.df_clean = None
        self.df_transformed = None
        self.df_final = None
        self.report = {}
        
    def phase1_load_and_explore(self):
        """Phase 1: Data Collection & Understanding"""
        print("\n" + "="*80)
        print("PHASE 1: DATA COLLECTION & UNDERSTANDING")
        print("="*80)
        
        # Load data
        self.df_original = pd.read_csv(self.data_path)
        print(f"\n✓ Data loaded: {self.df_original.shape}")
        
        # Store initial stats
        self.report['initial_shape'] = self.df_original.shape
        self.report['columns'] = list(self.df_original.columns)
        
        # Identify zeros in biological features
        impossible_zero_cols = ['Glucose', 'Diastolic_BP', 'Skin_Fold', 'Serum_Insulin', 'BMI']
        zero_summary = {}
        
        print("\nBiological Impossibilities (Zeros):")
        for col in impossible_zero_cols:
            if col in self.df_original.columns:
                zero_count = (self.df_original[col] == 0).sum()
                zero_pct = (zero_count / len(self.df_original)) * 100
                zero_summary[col] = {'count': zero_count, 'percentage': zero_pct}
                print(f"  {col:20s}: {zero_count:4d} ({zero_pct:5.2f}%)")
        
        self.report['zero_summary'] = zero_summary
        return self.df_original
    
    def phase2_clean_data(self):
        """Phase 2: Data Cleaning"""
        print("\n" + "="*80)
        print("PHASE 2: DATA CLEANING")
        print("="*80)
        
        self.df_clean = self.df_original.copy()
        
        # Replace impossible zeros with NaN
        impossible_zero_cols = ['Glucose', 'Diastolic_BP', 'Skin_Fold', 'Serum_Insulin', 'BMI']
        print("\nReplacing impossible zeros with NaN...")
        for col in impossible_zero_cols:
            if col in self.df_clean.columns:
                zero_count = (self.df_clean[col] == 0).sum()
                self.df_clean.loc[self.df_clean[col] == 0, col] = np.nan
                print(f"  {col}: {zero_count} zeros replaced")
        
        # Imputation - Median strategy
        print("\nApplying median imputation...")
        numeric_cols = self.df_clean.select_dtypes(include=[np.number]).columns.tolist()
        if 'Class' in numeric_cols:
            numeric_cols.remove('Class')
        
        imputer = SimpleImputer(strategy='median')
        self.df_clean[numeric_cols] = imputer.fit_transform(self.df_clean[numeric_cols])
        
        # Outlier treatment using IQR capping
        print("\nTreating outliers (IQR capping)...")
        outlier_counts = {}
        for col in numeric_cols:
            Q1 = self.df_clean[col].quantile(0.25)
            Q3 = self.df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            
            outliers = ((self.df_clean[col] < lower) | (self.df_clean[col] > upper)).sum()
            outlier_counts[col] = outliers
            
            self.df_clean[col] = self.df_clean[col].clip(lower=lower, upper=upper)
        
        self.report['outliers_treated'] = outlier_counts
        print(f"✓ Data cleaning complete. Shape: {self.df_clean.shape}")
        return self.df_clean
    
    def phase3_transform_data(self):
        """Phase 3: Data Transformation"""
        print("\n" + "="*80)
        print("PHASE 3: DATA TRANSFORMATION")
        print("="*80)
        
        self.df_transformed = self.df_clean.copy()
        
        # Feature Engineering
        print("\n1. Feature Engineering:")
        
        # Age groups
        bins_age = [0, 30, 50, 120]
        labels_age = ['young', 'middle-aged', 'senior']
        self.df_transformed['age_group'] = pd.cut(
            self.df_transformed['Age'], bins=bins_age, labels=labels_age, right=False
        )
        
        # BMI categories
        bins_bmi = [0, 18.5, 25, 30, 100]
        labels_bmi = ['underweight', 'normal', 'overweight', 'obese']
        self.df_transformed['bmi_category'] = pd.cut(
            self.df_transformed['BMI'], bins=bins_bmi, labels=labels_bmi, right=False
        )
        
        # Glucose categories
        bins_glucose = [0, 100, 126, 1000]
        labels_glucose = ['normal', 'prediabetic', 'diabetic']
        self.df_transformed['glucose_category'] = pd.cut(
            self.df_transformed['Glucose'], bins=bins_glucose, labels=labels_glucose, right=False
        )
        
        print("  ✓ Created: age_group, bmi_category, glucose_category")
        
        # Encoding
        print("\n2. Encoding:")
        age_mapping = {'young': 0, 'middle-aged': 1, 'senior': 2}
        bmi_mapping = {'underweight': 0, 'normal': 1, 'overweight': 2, 'obese': 3}
        
        self.df_transformed['age_group_encoded'] = self.df_transformed['age_group'].map(age_mapping)
        self.df_transformed['bmi_category_encoded'] = self.df_transformed['bmi_category'].map(bmi_mapping)
        
        # One-hot encoding for glucose category
        glucose_dummies = pd.get_dummies(self.df_transformed['glucose_category'], prefix='glucose')
        self.df_transformed = pd.concat([self.df_transformed, glucose_dummies], axis=1)
        
        print("  ✓ Applied ordinal and one-hot encoding")
        
        # Scaling
        print("\n3. Scaling (StandardScaler):")
        numerical_features = ['Pregnant', 'Glucose', 'Diastolic_BP', 'Skin_Fold',
                             'Serum_Insulin', 'BMI', 'Diabetes_Pedigree', 'Age']
        
        scaler = StandardScaler()
        self.df_transformed[numerical_features] = scaler.fit_transform(
            self.df_transformed[numerical_features]
        )
        
        print(f"  ✓ Scaled {len(numerical_features)} numerical features")
        print(f"✓ Transformation complete. Shape: {self.df_transformed.shape}")
        
        return self.df_transformed
    
    def phase4_reduce_dimensions(self):
        """Phase 4: Data Reduction"""
        print("\n" + "="*80)
        print("PHASE 4: DATA REDUCTION")
        print("="*80)
        
        # Prepare data
        X = self.df_transformed.drop('Class', axis=1, errors='ignore')
        X_num = X.select_dtypes(include=[np.number])
        y = self.df_transformed['Class'] if 'Class' in self.df_transformed.columns else None
        
        # Feature Selection
        print("\n1. Feature Selection (Mutual Information):")
        if y is not None:
            k = min(8, X_num.shape[1])
            selector = SelectKBest(mutual_info_classif, k=k)
            selector.fit(X_num.fillna(0), y)
            scores = pd.Series(selector.scores_, index=X_num.columns).sort_values(ascending=False)
            
            print(f"\nTop {k} features:")
            for i, (feature, score) in enumerate(scores.head(k).items(), 1):
                print(f"  {i}. {feature:25s}: {score:.4f}")
            
            self.report['top_features'] = scores.head(k).to_dict()
        
        # PCA
        print("\n2. PCA Analysis:")
        if X_num.shape[1] > 0:
            pca = PCA(n_components=0.95, random_state=42)
            pca.fit(X_num.fillna(0))
            
            print(f"  Components for 95% variance: {pca.n_components_}")
            print(f"  Explained variance: {pca.explained_variance_ratio_.sum():.4f}")
            
            self.report['pca_components'] = int(pca.n_components_)
        
        print("✓ Dimension reduction analysis complete")
        return X_num, y
    
    def phase5_handle_imbalance(self, X, y):
        """Phase 5: Data Imbalance Handling"""
        print("\n" + "="*80)
        print("PHASE 5: DATA IMBALANCE HANDLING")
        print("="*80)
        
        # Class distribution
        print("\n1. Class Distribution:")
        class_counts = Counter(y)
        print(f"  Class 0 (Non-diabetic): {class_counts[0]}")
        print(f"  Class 1 (Diabetic): {class_counts[1]}")
        
        imbalance_ratio = class_counts[0] / class_counts[1]
        print(f"  Imbalance ratio: {imbalance_ratio:.2f}")
        
        self.report['class_distribution'] = dict(class_counts)
        self.report['imbalance_ratio'] = imbalance_ratio
        
        # Apply SMOTE
        if SMOTE_AVAILABLE:
            print("\n2. Applying SMOTE:")
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X.fillna(0), y)
            
            print(f"  Before SMOTE: {X.shape}")
            print(f"  After SMOTE: {X_resampled.shape}")
            print(f"  New distribution: {Counter(y_resampled)}")
            
            self.report['smote_applied'] = True
            self.report['resampled_shape'] = X_resampled.shape
            
            return X_resampled, y_resampled
        else:
            print("\n  SMOTE not available (install imbalanced-learn)")
            return X, y
    
    def compare_models(self):
        """Compare model performance before and after preprocessing"""
        print("\n" + "="*80)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*80)
        
        # Raw data
        X_raw = self.df_original.drop('Class', axis=1)
        y_raw = self.df_original['Class']
        X_raw_filled = X_raw.fillna(X_raw.median())
        
        # Processed data
        X_proc = self.df_transformed.drop('Class', axis=1).select_dtypes(include=[np.number])
        y_proc = self.df_transformed['Class']
        
        # Train-test split
        X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
            X_raw_filled, y_raw, test_size=0.2, random_state=42
        )
        X_train_proc, X_test_proc, y_train_proc, y_test_proc = train_test_split(
            X_proc, y_proc, test_size=0.2, random_state=42
        )
        
        # Train models
        print("\nTraining Random Forest models...")
        rf_raw = RandomForestClassifier(random_state=42, n_estimators=100)
        rf_proc = RandomForestClassifier(random_state=42, n_estimators=100)
        
        rf_raw.fit(X_train_raw, y_train_raw)
        rf_proc.fit(X_train_proc, y_train_proc)
        
        # Evaluate
        acc_raw = accuracy_score(y_test_raw, rf_raw.predict(X_test_raw))
        acc_proc = accuracy_score(y_test_proc, rf_proc.predict(X_test_proc))
        
        print(f"\n1. Raw Data Accuracy: {acc_raw:.4f}")
        print(f"2. Processed Data Accuracy: {acc_proc:.4f}")
        print(f"\n✓ Improvement: {(acc_proc - acc_raw)*100:.2f}% accuracy gain")
        
        self.report['accuracy_raw'] = acc_raw
        self.report['accuracy_processed'] = acc_proc
        self.report['improvement'] = (acc_proc - acc_raw) * 100
        
        return acc_raw, acc_proc
    
    def save_results(self, output_dir='../data'):
        """Save cleaned dataset and report"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # Save cleaned dataset
        clean_path = output_dir / 'DiabetesCleaned.csv'
        self.df_transformed.to_csv(clean_path, index=False)
        print(f"\n✓ Cleaned dataset saved: {clean_path}")
        
        # Save report
        report_path = output_dir / 'preprocessing_report.json'
        with open(report_path, 'w') as f:
            json.dump(self.report, f, indent=2, default=str)
        print(f"✓ Report saved: {report_path}")
        
        return clean_path, report_path
    
    def run_full_pipeline(self):
        """Execute complete pipeline"""
        print("\n" + "="*80)
        print("DIABETES DATA PREPARATION - FULL PIPELINE")
        print("="*80)
        
        # Execute all phases
        self.phase1_load_and_explore()
        self.phase2_clean_data()
        self.phase3_transform_data()
        X, y = self.phase4_reduce_dimensions()
        X_resampled, y_resampled = self.phase5_handle_imbalance(X, y)
        
        # Compare models
        self.compare_models()
        
        # Save results
        self.save_results()
        
        print("\n" + "="*80)
        print("✓ PIPELINE COMPLETE!")
        print("="*80)
        
        return self.df_transformed


def main():
    """Main execution function"""
    # Initialize pipeline
    pipeline = DiabetesDataPreparation('../data/DiabetesMissingData.csv')
    
    # Run complete pipeline
    df_final = pipeline.run_full_pipeline()
    
    print(f"\nFinal dataset shape: {df_final.shape}")
    print(f"Final columns: {len(df_final.columns)}")
    
    return pipeline


if __name__ == "__main__":
    pipeline = main()
