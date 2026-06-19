import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless backend to prevent display errors
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

def load_data(file_path):
    """Loads the preprocessed alloy hardness dataset."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Cleaned dataset not found at {file_path}. Run preprocessing first.")
    return pd.read_csv(file_path)

def train_and_evaluate(df, elements, target_col):
    """Splits data, trains RandomForestRegressor, and evaluates performance."""
    print("Splitting data into features and target...")
    X = df[elements]
    y = df[target_col]
    
    # 80/20 train/test split with random_state=42 for reproducibility
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")
    
    # Initialize and train RandomForestRegressor
    print("Training RandomForestRegressor model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Predict and evaluate on train set
    y_train_pred = model.predict(X_train)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    
    # Predict and evaluate on test set
    y_test_pred = model.predict(X_test)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    return model, X_train, X_test, y_train, y_test, y_train_pred, y_test_pred, train_mae, train_r2, test_mae, test_r2

def save_metrics(train_mae, train_r2, test_mae, test_r2, output_path):
    """Saves the evaluation metrics to a text file."""
    metrics_text = []
    metrics_text.append("="*60)
    metrics_text.append("RANDOM FOREST REGRESSOR - MODEL EVALUATION METRICS")
    metrics_text.append("="*60)
    metrics_text.append(f"Train Mean Absolute Error (MAE): {train_mae:.3f} HV")
    metrics_text.append(f"Train R-squared (R2) Score:      {train_r2:.4f}")
    metrics_text.append("-"*60)
    metrics_text.append(f"Test Mean Absolute Error (MAE):  {test_mae:.3f} HV")
    metrics_text.append(f"Test R-squared (R2) Score:       {test_r2:.4f}")
    metrics_text.append("="*60)
    
    metrics_content = "\n".join(metrics_text)
    print("\n" + metrics_content + "\n")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(metrics_content)
    print(f"Model evaluation metrics saved to {output_path}")

def plot_feature_importances(model, elements, output_dir):
    """Plots and saves the random forest feature importances."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_elements = [elements[i] for i in indices]
    sorted_importances = importances[indices]
    
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    # Plot feature importances
    sns.barplot(x=sorted_importances, y=sorted_elements, hue=sorted_elements, palette="viridis", legend=False)
    
    plt.title("Random Forest Feature Importances for Vickers Hardness (HV)", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Relative Importance Score (Gini Importance)", fontsize=12)
    plt.ylabel("Alloying Element", fontsize=12)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "feature_importances.png")
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Feature importances plot saved to {output_path}")

def plot_predicted_vs_actual(y_train, y_train_pred, y_test, y_test_pred, output_dir):
    """Plots and saves a parity plot of predicted vs actual hardness values."""
    plt.figure(figsize=(8, 8))
    sns.set_theme(style="whitegrid")
    
    # Plot train and test predictions
    plt.scatter(y_train, y_train_pred, color='blue', alpha=0.5, label='Train Set', edgecolors='w', s=50)
    plt.scatter(y_test, y_test_pred, color='red', alpha=0.7, label='Test Set', edgecolors='w', s=60)
    
    # Draw reference diagonal line (y = x)
    all_vals = np.concatenate([y_train, y_test])
    min_val, max_val = all_vals.min() - 20, all_vals.max() + 20
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Perfect Parity (y=x)')
    
    plt.title("Actual vs. Predicted Vickers Hardness (HV)", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Actual Experimental Hardness (HV)", fontsize=12)
    plt.ylabel("Predicted Hardness (HV)", fontsize=12)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.legend(fontsize=11, loc='upper left')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "predicted_vs_actual.png")
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Predicted vs actual plot saved to {output_path}")

if __name__ == "__main__":
    CLEANED_DATA_PATH = os.path.join("data", "cleaned_alloy_hardness.csv")
    EVAL_OUTPUT_PATH = os.path.join("data", "model_evaluation.txt")
    PLOTS_DIR = "plots"
    
    # 1. Load data
    df = load_data(CLEANED_DATA_PATH)
    
    # 2. Setup features and target
    elements = ['Al', 'Cr', 'Hf', 'Mo', 'Nb', 'Re', 'Ta', 'Ti', 'V', 'W', 'Zr']
    target_col = 'Hardness_HV'
    
    # 3. Train and evaluate model
    results = train_and_evaluate(df, elements, target_col)
    model, X_train, X_test, y_train, y_test, y_train_pred, y_test_pred, train_mae, train_r2, test_mae, test_r2 = results
    
    # 4. Save evaluation metrics
    save_metrics(train_mae, train_r2, test_mae, test_r2, EVAL_OUTPUT_PATH)
    
    # 5. Generate and save plots
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_feature_importances(model, elements, PLOTS_DIR)
    plot_predicted_vs_actual(y_train, y_train_pred, y_test, y_test_pred, PLOTS_DIR)
    
    print("\nModel training and evaluation completed successfully! All outputs generated.")
