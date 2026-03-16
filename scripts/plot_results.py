#!/usr/bin/env python3
"""Generate model comparison plots from existing benchmark results."""

import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from app.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def plot_model_comparison(results_file, output_dir=None):
    """Create comprehensive comparison plots from benchmark results."""
    # Load results
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    # Prepare data for plotting
    metrics_data = []
    for model_name, metrics in results.items():
        if metrics.get('evaluated_users', 0) > 0:  # Only include models that were evaluated
            metrics_data.append({
                'Model': model_name.upper(),
                'NDCG@10': metrics.get('ndcg_at_k', 0),
                'Recall@10': metrics.get('recall_at_k', 0),
                'Precision@10': metrics.get('precision_at_k', 0),
                'Users Evaluated': metrics.get('evaluated_users', 0),
                'Training Time (s)': metrics.get('training_time', 0),
                'Evaluation Time (s)': metrics.get('evaluation_time', 0)
            })
    
    if not metrics_data:
        logger.warning("No models with valid evaluation results to plot")
        return None, None
    
    df = pd.DataFrame(metrics_data)
    
    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: NDCG@10
    ax1 = axes[0, 0]
    bars1 = ax1.bar(df['Model'], df['NDCG@10'], color=sns.color_palette("husl", len(df)))
    ax1.set_title('NDCG@10', fontweight='bold')
    ax1.set_ylabel('Score')
    ax1.tick_params(axis='x', rotation=45)
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 2: Recall@10
    ax2 = axes[0, 1]
    bars2 = ax2.bar(df['Model'], df['Recall@10'], color=sns.color_palette("husl", len(df)))
    ax2.set_title('Recall@10', fontweight='bold')
    ax2.set_ylabel('Score')
    ax2.tick_params(axis='x', rotation=45)
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 3: Precision@10
    ax3 = axes[0, 2]
    bars3 = ax3.bar(df['Model'], df['Precision@10'], color=sns.color_palette("husl", len(df)))
    ax3.set_title('Precision@10', fontweight='bold')
    ax3.set_ylabel('Score')
    ax3.tick_params(axis='x', rotation=45)
    for bar in bars3:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 4: Users Evaluated
    ax4 = axes[1, 0]
    bars4 = ax4.bar(df['Model'], df['Users Evaluated'], color=sns.color_palette("Greens", len(df)))
    ax4.set_title('Users Evaluated', fontweight='bold')
    ax4.set_ylabel('Count')
    ax4.tick_params(axis='x', rotation=45)
    for bar in bars4:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{int(height)}', ha='center', va='bottom', fontsize=10)
    
    # Plot 5: Training Time
    ax5 = axes[1, 1]
    bars5 = ax5.bar(df['Model'], df['Training Time (s)'], color=sns.color_palette("Oranges", len(df)))
    ax5.set_title('Training Time (seconds)', fontweight='bold')
    ax5.set_ylabel('Time (s)')
    ax5.tick_params(axis='x', rotation=45)
    for bar in bars5:
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 6: Evaluation Time
    ax6 = axes[1, 2]
    bars6 = ax6.bar(df['Model'], df['Evaluation Time (s)'], color=sns.color_palette("Reds", len(df)))
    ax6.set_title('Evaluation Time (seconds)', fontweight='bold')
    ax6.set_ylabel('Time (s)')
    ax6.tick_params(axis='x', rotation=45)
    for bar in bars6:
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    # Save the plot
    if output_dir is None:
        output_dir = Path("artifacts")
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "model_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"Model comparison plot saved to {plot_path}")
    
    # Also create a metrics summary table
    fig2, ax = plt.subplots(figsize=(12, 8))
    ax.axis('tight')
    ax.axis('off')
    
    # Prepare table data
    table_data = []
    headers = ['Model', 'NDCG@10', 'Recall@10', 'Precision@10', 'Users', 'Train Time', 'Eval Time']
    
    for _, row in df.iterrows():
        table_data.append([
            row['Model'],
            f"{row['NDCG@10']:.4f}",
            f"{row['Recall@10']:.4f}",
            f"{row['Precision@10']:.4f}",
            f"{int(row['Users Evaluated'])}",
            f"{row['Training Time (s)']:.2f}s",
            f"{row['Evaluation Time (s)']:.2f}s"
        ])
    
    # Create table
    table = ax.table(cellText=table_data, colLabels=headers, 
                    cellLoc='center', loc='center',
                    colColours=['#f3f3f3']*len(headers))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Style the table
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    plt.title('Model Performance Summary Table', fontsize=14, fontweight='bold', pad=20)
    
    # Save table
    table_path = output_dir / "model_comparison_table.png"
    plt.savefig(table_path, dpi=300, bbox_inches='tight')
    logger.info(f"Model comparison table saved to {table_path}")
    
    plt.show()
    
    return plot_path, table_path


def main():
    setup_logging()
    
    # Default results file
    results_file = Path("artifacts/simple_benchmark_results.json")
    
    if not results_file.exists():
        logger.error(f"Results file not found: {results_file}")
        logger.info("Please run the benchmark first: python3 scripts/simple_benchmark.py --plot")
        return
    
    logger.info(f"Loading results from {results_file}")
    plot_path, table_path = plot_model_comparison(results_file)
    
    if plot_path and table_path:
        logger.info("✅ Plots generated successfully!")
        logger.info(f"📊 Comparison plot: {plot_path}")
        logger.info(f"📋 Summary table: {table_path}")
    else:
        logger.error("❌ Failed to generate plots")


if __name__ == "__main__":
    main()
