# Data Dictionary - Diabetes Prediction Dataset

## Original Features

| Feature | Description | Type | Unit | Valid Range |
|---------|-------------|------|------|-------------|
| **Pregnant** | Number of times pregnant | Integer | Count | 0-17 |
| **Glucose** | Plasma glucose concentration (2 hours in oral glucose tolerance test) | Float | mg/dL | 44-199 |
| **Diastolic_BP** | Diastolic blood pressure | Float | mm Hg | 24-122 |
| **Skin_Fold** | Triceps skin fold thickness | Float | mm | 7-99 |
| **Serum_Insulin** | 2-Hour serum insulin | Float | mu U/ml | 14-846 |
| **BMI** | Body mass index (weight in kg/(height in m)²) | Float | kg/m² | 18.2-67.1 |
| **Diabetes_Pedigree** | Diabetes pedigree function (genetic influence) | Float | Score | 0.078-2.42 |
| **Age** | Age in years | Integer | Years | 21-81 |
| **Class** | Target variable (diabetes diagnosis) | Binary | 0/1 | 0=Non-diabetic, 1=Diabetic |

---

## Engineered Features

### Categorical Features

| Feature | Description | Categories | Encoding Type |
|---------|-------------|------------|---------------|
| **age_group** | Age categorization | young (0-29), middle-aged (30-49), senior (50+) | Ordinal |
| **age_group_encoded** | Numeric encoding of age_group | 0=young, 1=middle-aged, 2=senior | Ordinal (0-2) |
| **bmi_category** | BMI classification | underweight (<18.5), normal (18.5-24.9), overweight (25-29.9), obese (30+) | Ordinal |
| **bmi_category_encoded** | Numeric encoding of bmi_category | 0=underweight, 1=normal, 2=overweight, 3=obese | Ordinal (0-3) |
| **glucose_category** | Glucose level classification | normal (<100), prediabetic (100-125), diabetic (126+) | Nominal |
| **glucose_normal** | One-hot: Normal glucose level | 0 or 1 | Binary |
| **glucose_prediabetic** | One-hot: Prediabetic glucose level | 0 or 1 | Binary |
| **glucose_diabetic** | One-hot: Diabetic glucose level | 0 or 1 | Binary |

---

## Data Quality Issues Addressed

### 1. Missing Values (Disguised as Zeros)

**Problem**: Biological measurements cannot be zero, but dataset contains zeros indicating missing data.

| Feature | Zero Count | Percentage | Treatment |
|---------|------------|------------|-----------|
| Glucose | ~5 | ~0.65% | Replaced with NaN, then median imputed |
| Diastolic_BP | ~35 | ~4.56% | Replaced with NaN, then median imputed |
| Skin_Fold | ~227 | ~29.56% | Replaced with NaN, then median imputed |
| Serum_Insulin | ~374 | ~48.70% | Replaced with NaN, then median imputed |
| BMI | ~11 | ~1.43% | Replaced with NaN, then median imputed |

**Imputation Strategy**: Median imputation chosen for robustness against outliers in medical data.

### 2. Outliers

**Detection Method**: IQR (Interquartile Range) method with k=1.5

**Treatment**: Capping/Winsorization - outliers clipped to lower and upper bounds rather than removed to preserve sample size.

### 3. Class Imbalance

**Original Distribution**:
- Class 0 (Non-diabetic): ~500 samples (~65%)
- Class 1 (Diabetic): ~268 samples (~35%)
- Imbalance Ratio: ~1.87:1

**Treatment**: SMOTE (Synthetic Minority Over-sampling Technique) applied to balance classes for model training.

---

## Preprocessing Steps Applied

### Phase 1: Data Collection & Understanding
- Loaded dataset (768 rows × 9 columns)
- Identified biological impossibilities
- Detected data type inconsistencies
- Analyzed outliers using IQR method

### Phase 2: Data Cleaning
- Replaced impossible zeros with NaN
- Applied median imputation for missing values
- Treated outliers using IQR capping method
- Validated data consistency

### Phase 3: Data Transformation
- **Feature Engineering**: Created age_group, bmi_category, glucose_category
- **Encoding**: Applied ordinal encoding for ordered categories, one-hot encoding for nominal
- **Scaling**: Standardized numerical features using StandardScaler (mean=0, std=1)

### Phase 4: Data Reduction
- **Feature Selection**: Analyzed feature importance using mutual information
- **PCA**: Determined optimal components for 95% variance retention
- **Correlation Analysis**: Identified multicollinearity issues

### Phase 5: Data Imbalance Handling
- Analyzed class distribution
- Applied SMOTE for balanced training data
- Validated resampled distribution

---

## Clinical Reference Ranges

### Glucose Levels (mg/dL)
- **Normal**: < 100 (fasting)
- **Prediabetes**: 100-125 (fasting)
- **Diabetes**: ≥ 126 (fasting)

### Blood Pressure (mm Hg)
- **Normal**: < 80 (diastolic)
- **Elevated**: 80-89 (diastolic)
- **High**: ≥ 90 (diastolic)

### BMI (kg/m²)
- **Underweight**: < 18.5
- **Normal**: 18.5-24.9
- **Overweight**: 25-29.9
- **Obese**: ≥ 30

---

## Usage Notes

1. **Scaled Features**: All numerical features are standardized (mean=0, std=1) in the final dataset
2. **Missing Values**: All missing values have been imputed - no NaN values remain
3. **Outliers**: Extreme values have been capped to reasonable bounds
4. **Target Variable**: 'Class' column (0=Non-diabetic, 1=Diabetic) is the prediction target
5. **Categorical Features**: Both original categorical strings and encoded numeric versions are included

---

## File Outputs

- **DiabetesCleaned.csv**: Final processed dataset ready for modeling
- **preprocessing_report.json**: Detailed statistics and metrics from preprocessing
- **This document**: Complete data dictionary and preprocessing documentation

---

## References

1. UCI Machine Learning Repository - Pima Indians Diabetes Database
2. American Diabetes Association - Diagnostic Criteria
3. WHO BMI Classification Standards
4. Clinical Guidelines for Blood Pressure and Glucose Levels
