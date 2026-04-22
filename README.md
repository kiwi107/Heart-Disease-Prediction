# Heart Disease Prediction

A machine learning project that applies classification and clustering techniques to predict the presence of heart disease in patients, using a dataset of 918 clinical records.

---

## Dataset

**Source:** [Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) — Kaggle  
**Size:** 918 records, 12 features

| Feature | Description |
|---|---|
| Age | Patient age in years |
| Sex | Biological sex (M/F) |
| ChestPainType | Type of chest pain (ATA, NAP, ASY, TA) |
| RestingBP | Resting blood pressure (mm Hg) |
| Cholesterol | Serum cholesterol (mg/dl) |
| FastingBS | Fasting blood sugar > 120 mg/dl (1 = true, 0 = false) |
| RestingECG | Resting electrocardiogram results |
| MaxHR | Maximum heart rate achieved |
| ExerciseAngina | Exercise-induced angina (Y/N) |
| Oldpeak | ST depression induced by exercise |
| ST_Slope | Slope of the peak exercise ST segment |
| HeartDisease | Target variable (1 = disease, 0 = no disease) |

---

## Project Structure

```
heart-disease-prediction/
├── heart.csv
├── heart_disease_prediction.ipynb
├── requirements.txt
└── README.md
```

---

## Methodology

### 1. Data Preprocessing
- Checked for and removed missing values and duplicates
- Detected and handled zero-value placeholders in the Cholesterol column by replacing them with the column mean (after confirming approximate normality)
- Applied **Z-score** outlier removal for normally distributed features (Age, RestingBP, Cholesterol, MaxHR)
- Applied **IQR** outlier removal for non-normal features (Oldpeak)

### 2. Exploratory Data Analysis
- Correlation matrix to assess linear relationships between numerical features
- Histograms and Q-Q plots to assess normality of each numerical feature
- Bar plots for frequency distributions of categorical features

### 3. Dimensionality Reduction
- **PCA** (2 components) applied after preprocessing to visualize class separability
- Results showed partial but overlapping separation between the two classes

### 4. Classification Models
Four models were trained and evaluated:

| Model | Tuning Method | Notes |
|---|---|---|
| Naive Bayes | Grid Search (var_smoothing) | Threshold adjusted to 0.3 |
| SVM | Grid Search (C, gamma, kernel, class_weight) | Threshold adjusted to 0.3 |
| K-Nearest Neighbors | Grid Search (n_neighbors, weights, metric) | Threshold adjusted to 0.3 |
| Decision Tree | Grid Search (criterion, max_depth, min_samples) | Default threshold (0.5) optimal |

All models were tuned using **5-fold cross-validation** optimizing **F1 score**.

**Threshold tuning:** Because false negatives carry higher clinical cost than false positives in heart disease screening, probability thresholds were adjusted to maximize recall while maintaining a reasonable F1 score.

### 5. Evaluation Metrics
- Precision, Recall, F1 Score
- Confusion Matrix
- ROC Curve and AUC
- Precision-Recall Curve
- Probability Density Function (PDF) visualization per class

### 6. Clustering Analysis
- **Hierarchical clustering** (Ward linkage) with dendrogram visualization
- **Silhouette score** used to assess cluster quality
- Low silhouette score (~0.13) is consistent with the significant feature overlap observed in PCA

---

## Key Findings

- KNN achieved the highest ROC AUC and recall, making it the most reliable classifier for this dataset
- Decision Tree had lower ROC AUC but maintained acceptable recall at the default threshold
- PCA and clustering both confirmed significant overlap between the two classes, suggesting the features alone do not perfectly separate heart disease presence from absence
- Replacing zero cholesterol values with the column mean had a meaningful impact on data quality

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scipy
scikit-learn
```

Install with:

```bash
pip install -r requirements.txt
```

---

## Usage

1. Clone the repository
2. Install dependencies
3. Place `heart.csv` in the project root
4. Run the notebook `heart_disease_prediction.ipynb` top to bottom
