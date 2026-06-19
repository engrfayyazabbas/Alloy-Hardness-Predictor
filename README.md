# Alloy Hardness Predictor: Machine Learning for Metallurgy

This project implements a machine learning workflow to predict the **Vickers Hardness (HV)** of metallic alloys (specifically Refractory High-Entropy Alloys, or RHEAs) based on their elemental compositions.

Vickers hardness is a critical mechanical property indicating resistance to plastic deformation, and predicting it directly from elemental chemistry accelerates alloy discovery by bypassing slow, expensive experimental casting and indentation tests.

---

## Project Objectives
1. **Acquire & Preprocess:** Parse complex chemical formulas into separate elemental weight/atomic percentages and normalize them.
2. **Exploratory Data Analysis (EDA):** Analyze elemental ranges and correlation structures to extract metallurgical insights.
3. **Model Development:** Train a Random Forest regression model to predict alloy hardness based on elemental composition and identify which elements have the highest strengthening effects.

---

## Folder Structure

```text
├── data/                       # Contains dataset files and reports
│   ├── raw_alloy_hardness.csv        # Downloader raw data
│   ├── cleaned_alloy_hardness.csv    # Preprocessed and normalized compositions
│   ├── descriptive_statistics.txt    # Summary statistics of compositions and target
│   └── model_evaluation.txt         # MAE and R-squared metrics for training
├── notebooks/                  # Interactive notebooks
│   └── exploration.ipynb             # Jupyter Notebook for interactive EDA
├── plots/                      # Generated visualization plots
│   ├── hardness_distribution.png     # Vickers hardness histogram with KDE
│   ├── correlation_heatmap.png        # Pearson correlation matrix heatmap
│   ├── element_ranges.png            # Boxplot of element concentration ranges
│   ├── element_scatter_plots.png     # Scatter plots with regression lines
│   ├── feature_importances.png       # Random Forest Gini feature importances
│   └── predicted_vs_actual.png       # Model parity plot (predicted vs actual)
├── src/                        # Core Python scripts
│   ├── data_preprocessing.py         # Data fetching, cleaning, parsing and normalization
│   ├── eda.py                        # Statistical analysis and EDA plot generation
│   └── train.py                      # Train/test split, model training and evaluation
├── requirements.txt            # Project dependencies list
└── README.md                   # Project documentation
```

---

## Machine Learning & Metallurgical Methodology

### 1. Data Cleaning and Processing
- **Missing Values:** Dropped 295 rows with missing target values (`V_Hardness_response`), resulting in 291 valid samples.
- **Typo Correction:** Replaced the typo `H` with `Hf` (Hafnium) in the formula `H10Mo10Nb40Re15V25` to reflect standard metallurgical elements.
- **Formula Parsing:** Extracted atomic percentages using regular expressions for 11 refractory elements: `Al`, `Cr`, `Hf`, `Mo`, `Nb`, `Re`, `Ta`, `Ti`, `V`, `W`, `Zr`.
- **Normalization:** Ensured elemental concentrations in every alloy sum to exactly 100%.

### 2. Model Performance
An 80/20 train/test split was used (`random_state=42`). A `RandomForestRegressor` with 100 trees was trained to predict Vickers Hardness:

- **Test Mean Absolute Error (MAE):** **29.320 HV**
  - Represents a low prediction error of **~5.8%** relative to the dataset average hardness of 505 HV.
- **Test R-squared ($R^2$) Score:** **0.6525**
  - Shows that elemental chemistry alone explains **~65%** of the hardness variance. (The remaining variance is determined by processing history, e.g., annealing, cooling rate, phase configuration).

### 3. Key Metallurgical Insights
According to Gini feature importances:
- **Tungsten (W)**, **Vanadium (V)**, and **Molybdenum (Mo)** are the most critical predictors of alloy hardness.
- This aligns with metallurgical principles: W and Mo are heavy refractory elements with exceptionally large shear moduli and atomic radii, causing strong **solid-solution strengthening** in the body-centered cubic (BCC) matrix.

---

## How to Run Locally

### 1. Prerequisites
Ensure you have Python (version 3.8 or higher) installed.

### 2. Setup Virtual Environment
Clone this project or open the folder, and run the following in your terminal:
```bash
# Create environment
python -m venv venv

# Activate environment
# On Windows (Command Prompt or PowerShell):
.\venv\Scripts\activate

# On macOS or Linux:
source venv/bin/activate
```

### 3. Install Dependencies
Install all required libraries using the `requirements.txt` file:
```bash
pip install -r requirements.txt
```

### 4. Run the Workflow
Execute the scripts in order:

1. **Step 1: Download & Preprocess Data**
   ```bash
   python src/data_preprocessing.py
   ```
2. **Step 2: Generate EDA & Plots**
   ```bash
   python src/eda.py
   ```
3. **Step 3: Train and Evaluate Model**
   ```bash
   python src/train.py
   ```

Outputs (TXT summaries, CSVs, and PNG plots) will be created inside the `/data` and `/plots` directories.
