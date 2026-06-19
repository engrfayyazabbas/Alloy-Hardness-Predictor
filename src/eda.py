import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless backend to prevent display errors
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(file_path):
    """Loads the cleaned dataset."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Cleaned dataset not found at {file_path}. Run preprocessing first.")
    return pd.read_csv(file_path)

def generate_descriptive_stats(df, elements, output_path):
    """Computes and saves descriptive statistics for the dataset."""
    print("Generating descriptive statistics...")
    
    stats_df = df[elements + ['Hardness_HV', 'Hardness_Error']].describe().T
    
    # Calculate sparsity (percentage of alloys that contain the element)
    sparsity = []
    for el in elements:
        pct_present = (df[el] > 0).mean() * 100.0
        sparsity.append(pct_present)
    
    # Add sparsity to descriptive statistics for elements
    element_stats = stats_df.loc[elements].copy()
    element_stats['Presence_Pct'] = sparsity
    
    summary_text = []
    summary_text.append("="*60)
    summary_text.append("METALLIC ALLOY HARDNESS DATASET - DESCRIPTIVE STATISTICS")
    summary_text.append("="*60)
    summary_text.append(f"Total Alloys (samples): {len(df)}")
    summary_text.append(f"Number of alloying elements: {len(elements)}")
    summary_text.append("-"*60)
    summary_text.append("\nTarget Property (Vickers Hardness - HV) Statistics:")
    summary_text.append(stats_df.loc[['Hardness_HV', 'Hardness_Error']].to_string())
    summary_text.append("\n" + "-"*60)
    summary_text.append("\nElement Composition Statistics (Weight/Atomic %):")
    summary_text.append(element_stats.to_string())
    summary_text.append("\n" + "="*60)
    
    summary_content = "\n".join(summary_text)
    print(summary_content)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(summary_content)
    print(f"Descriptive statistics saved to {output_path}")

def plot_hardness_distribution(df, output_dir):
    """Plots and saves the distribution of Vickers Hardness."""
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    # Custom vibrant palette
    teal_color = "#008080"
    
    sns.histplot(data=df, x='Hardness_HV', kde=True, color=teal_color, bins=25, edgecolor='black', alpha=0.7)
    
    plt.title("Distribution of Vickers Hardness (HV) in RHEA Dataset", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Vickers Hardness (HV)", fontsize=12)
    plt.ylabel("Count / Frequency", fontsize=12)
    
    # Add summary statistics text on the plot
    mean_hv = df['Hardness_HV'].mean()
    median_hv = df['Hardness_HV'].median()
    std_hv = df['Hardness_HV'].std()
    min_hv = df['Hardness_HV'].min()
    max_hv = df['Hardness_HV'].max()
    
    stats_text = f"Mean: {mean_hv:.1f} HV\nMedian: {median_hv:.1f} HV\nStd Dev: {std_hv:.1f} HV\nRange: {min_hv:.1f} - {max_hv:.1f} HV"
    plt.text(0.95, 0.95, stats_text, transform=plt.gca().transAxes,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='gray'))
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "hardness_distribution.png")
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Hardness distribution plot saved to {output_path}")

def plot_correlation_heatmap(df, elements, output_dir):
    """Plots and saves the Pearson correlation matrix heatmap."""
    plt.figure(figsize=(12, 10))
    sns.set_theme(style="white")
    
    # Compute correlation matrix
    corr_cols = elements + ['Hardness_HV']
    corr_matrix = df[corr_cols].corr()
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Plot heatmap
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmax=1.0, vmin=-1.0, center=0,
                annot=True, fmt=".2f", square=True, linewidths=.5, 
                cbar_kws={"shrink": .8, "label": "Pearson Correlation Coefficient"},
                annot_kws={"size": 9})
    
    plt.title("Pearson Correlation Heatmap: Composition vs. Vickers Hardness", fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    output_path = os.path.join(output_dir, "correlation_heatmap.png")
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Correlation heatmap saved to {output_path}")

def plot_element_ranges(df, elements, output_dir):
    """Plots and saves the concentration ranges of each element."""
    plt.figure(figsize=(12, 6))
    sns.set_theme(style="whitegrid")
    
    # Melt dataframe for element concentrations
    df_melted = df.melt(id_vars=['Composition'], value_vars=elements, 
                        var_name='Element', value_name='Percentage')
    
    # Filter out 0% values to show ranges where elements are actually present
    df_present = df_melted[df_melted['Percentage'] > 0]
    
    sns.boxplot(data=df_present, x='Element', y='Percentage', hue='Element', palette='viridis', legend=False)
    
    plt.title("Elemental Concentration Ranges in Alloys (when present)", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Alloying Element", fontsize=12)
    plt.ylabel("Concentration (Atomic/Weight %)", fontsize=12)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, "element_ranges.png")
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Element ranges plot saved to {output_path}")

def plot_top_correlations(df, elements, output_dir):
    """Identifies top correlated elements and plots regression scatter plots."""
    corr = df[elements + ['Hardness_HV']].corr()['Hardness_HV'].drop('Hardness_HV')
    
    # Get top 2 positively correlated and top 2 negatively correlated elements
    sorted_corr = corr.sort_values()
    top_neg = sorted_corr.head(2).index.tolist()
    top_pos = sorted_corr.tail(2).index.tolist()
    top_elements = top_pos + top_neg
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    sns.set_theme(style="whitegrid")
    
    for i, elem in enumerate(top_elements):
        row = i // 2
        col = i % 2
        ax = axes[row, col]
        
        # Color: positive correlations are blue, negative are red
        color = '#1f77b4' if corr[elem] > 0 else '#d62728'
        
        # Filter for alloys containing the element to see active relationship
        df_elem = df[df[elem] > 0]
        
        sns.regplot(data=df_elem, x=elem, y='Hardness_HV', ax=ax,
                    color=color, scatter_kws={'alpha':0.6, 'edgecolor':'w'},
                    line_kws={'color':'black', 'linewidth':2})
        
        ax.set_title(f"Hardness vs. {elem} (r = {corr[elem]:.2f})", fontsize=14, fontweight='bold')
        ax.set_xlabel(f"{elem} Concentration (%)", fontsize=11)
        ax.set_ylabel("Vickers Hardness (HV)", fontsize=11)
        
    plt.suptitle("Top Correlation Relationships with Vickers Hardness (when element is present)", fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout()
    output_path = os.path.join(output_dir, "element_scatter_plots.png")
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Top correlations scatter plots saved to {output_path}")

if __name__ == "__main__":
    CLEANED_DATA_PATH = os.path.join("data", "cleaned_alloy_hardness.csv")
    STATS_OUTPUT_PATH = os.path.join("data", "descriptive_statistics.txt")
    PLOTS_DIR = "plots"
    
    # 1. Load data
    df = load_data(CLEANED_DATA_PATH)
    
    # 2. Get list of elements
    elements = ['Al', 'Cr', 'Hf', 'Mo', 'Nb', 'Re', 'Ta', 'Ti', 'V', 'W', 'Zr']
    
    # 3. Generate descriptive statistics
    generate_descriptive_stats(df, elements, STATS_OUTPUT_PATH)
    
    # 4. Generate visual plots
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_hardness_distribution(df, PLOTS_DIR)
    plot_correlation_heatmap(df, elements, PLOTS_DIR)
    plot_element_ranges(df, elements, PLOTS_DIR)
    plot_top_correlations(df, elements, PLOTS_DIR)
    
    print("\nEDA completed successfully! All plots generated in the 'plots/' directory.")
