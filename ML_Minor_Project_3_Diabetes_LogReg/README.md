# Binary Diabetes Prediction — Preprocessed Class-Balanced Logistic Regression

**Student:** Bhawani Shankar  
**Dataset:** Pima Indians Diabetes Dataset (`diabetes.csv`, `768 × 9`)  
**Model:** `SimpleImputer(strategy="median")` → `StandardScaler()` → `LogisticRegression(class_weight="balanced")`

## Repository Contents
- `BhawaniShankar_Pima_Diabetes_LogisticRegression.ipynb` — Complete executed Jupyter Notebook with EDA, zero-cleaning, Stratified CV, test diagnostics, ROC/PR curves, threshold trade-off, and odds-ratio interpretability.
- `BhawaniShankar_Pima_Diabetes_LogisticRegression.pdf` — Submission-ready PDF report.
- `BhawaniShankar_Diabetes_Pipeline.py` — Clean standalone Python script implementing the leak-free pipeline.
- `diabetes.csv` — Raw Pima Indians Diabetes dataset (`768 × 9`).
- `diabetes_cleaned.csv` — Reference cleaned dataset with invalid zeros replaced by `NaN` and median-imputed.
- `requirements.txt` & `.gitignore`

## Run Locally
```bash
pip install -r requirements.txt
python BhawaniShankar_Diabetes_Pipeline.py
```
