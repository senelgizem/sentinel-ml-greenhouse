# Sentinel-1/2 Tabular – RF vs LightGBM vs XGBoost
 
This repository benchmarks three machine-learning models
(**Random Forest**, **LightGBM**, and **XGBoost**) on satellite-derived tabular features 
(e.g., spectral indices, SAR VV/VH metrics, temporal statistics)
for agricultural/environmental classification task.

This project is based on research conducted during my PhD, focusing on greenhouse detection using Earth Observation (EO) features.

### Key Features
- Automated **data cleaning** and class filtering
- **Random Forest baseline** comparison
- **LightGBM** (base + hyperparameter-tuned versions)
- **XGBoost** (hyperparameter-tuned)
- Feature importance analysis
- Comprehensive confusion matrices (raw + normalized)
- Classification reports with precision, recall, F1-score

## 📁 Project Structure
sentinel-ml-greenhouse/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── LICENSE                        # MIT License
├── .gitignore                     # Git ignore rules
├── src/
│   └── train_models.py           # Main training script
├── data/
│   ├── Training_samples.csv      # Training data (user-provided)
│   └── Validation_samples.csv    # Validation/test data (user-provided)
└── outputs/                       # Generated results (plots, reports)
    ├── feature_importance/
    ├── confusion_matrices/
    └── classification_reports/
    
## Data
Place your CSV files in the `data/` directory:
- `data/Training_samples.csv`
- `data/Validation_samples.csv`

**CSV Format:**
| Column 1 | Column 2 | Column 3 | ... | Column N |
|----------|----------|----------|-----|----------|
| **Label** | **Feature 1** | **Feature 2** | ... | **Feature M** |
| 1 | 0.45 | 0.62 | ... | 0.89 |
| 0 | 0.23 | 0.78 | ... | 0.12 |

- **First column:** Class label (integer or string, e.g., 0=non-greenhouse, 1=greenhouse)
- **Remaining columns:** Features (bands, spectral indices, SAR metrics, temporal statistics, etc.)

**Example features:**
- Spectral indices: NDVI, GNDVI, EVI, BSI
- Sentinel-1: VV, VH, VV/VH ratio
- Texture metrics: mean, std, contrast
- Temporal stats: seasonal means, anomalies

### **Run the Pipeline**
```bash
python src/train_models.py
```

The script will:
- Load and clean data
- Train Random Forest (baseline)
- Train LightGBM (base + tuned)
- Train XGBoost (tuned)
- Generate classification reports
- Display feature importance plots
- Generate confusion matrices

---
## 📊 Models Included

### 🔹 **Random Forest (Baseline)**
- Simple ensemble tree method for quick baseline
- Hyperparameters: Default scikit-learn settings
- Purpose: Quick reference for comparison

### 🔹 **LightGBM**
- **Base Model:** Fixed hyperparameters, good for quick experiments
- **Tuned Model:** Grid-searched optimization over:
  - `learning_rate` → [0.01, 0.05, 0.1]
  - `num_leaves` → [10, 20, 30]
  - `max_depth` → [3, 5, -1]
  - `min_data_in_leaf` → [20, 40]
  - `feature_fraction` → [0.8, 1.0]
- Metrics: F1-macro (cross-validated)

### 🔹 **XGBoost**
- Grid-searched hyperparameter tuning over:
  - `learning_rate` → [0.01, 0.1]
  - `max_depth` → [3, 6, 10]
  - `n_estimators` → [100, 300]
  - `subsample` → [0.7, 1.0]
  - `colsample_bytree` → [0.8, 1.0]
- Metrics: F1-macro (cross-validated)
- Evaluation: Full confusion matrix analysis

  
## 📈 Expected Outputs

### Console Output:
```
===== Random Forest (Baseline) =====
Accuracy: 0.875
F1 macro: 0.820
Classification report: ...

===== LightGBM (Tuned) =====
Best parameters (LGBM): {'learning_rate': 0.05, 'num_leaves': 20, ...}
Accuracy: 0.920
F1 macro: 0.910

===== XGBoost (Tuned) =====
Best parameters (XGB): {'learning_rate': 0.1, 'max_depth': 6, ...}
Accuracy: 0.925
F1 macro: 0.915
```

### Visual Outputs:
- **Feature Importance Plots:** Top 20 features for each tuned model
- **Confusion Matrices:** Raw counts and normalized (%)
- **Classification Reports:** Precision, Recall, F1-score per class

 
🔧 Note: This repository is currently being updated with improved structure, documentation, and visuals.

## License

This project is licensed under the **MIT License** - see [LICENSE](LICENSE) file for details.

Last updated: June 2026
