# Sentinel-1/2 Tabular Benchmark – RF vs LightGBM vs XGBoost
 
This repository benchmarks three machine-learning models
(Random Forest, LightGBM, and XGBoost) on satellite-derived tabular features
(e.g., spectral indices, SAR VV/VH metrics, temporal statistics).

It is based on research conducted during my PhD in Geomatics Engineering, focusing on greenhouse detection using EO features.

## 📁 Data

Place your CSVs here:

- `data/Training_samples.csv`
- `data/Validation_samples.csv`

Format:

- First column: class label  
- Remaining columns: features (bands, indices, texture, etc.)


## This script will: 

- Clean the data

- Train:

 💡 Random Forest (baseline)

 💡 LightGBM (base + hyperparameter-tuned)

 💡 XGBoost (hyperparameter-tuned)

- Produce:

  Feature importance plots

  Classification reports

  Confusion matrices (raw + normalized)

📊 Models Included

🔹 Random Forest

Baseline discriminative tree model.

🔹 LightGBM

Base configuration

Grid-searched optimized model

Feature importance plots

🔹 XGBoost

Grid-searched hyperparameters

Full confusion matrix evaluation

🔧 Note: This repository is currently being updated with improved structure, documentation, and visuals.

## ▶️ How to run

```bash

cd sentinel-ml-greenhouse
python src/train_models.py
