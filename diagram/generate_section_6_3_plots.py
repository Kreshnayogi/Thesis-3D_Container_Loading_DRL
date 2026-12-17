import os
import matplotlib.pyplot as plt
import numpy as np

# Set plot style for thesis
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 16,
    'axes.titlesize': 18,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 12,
})

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
diagram_dir = os.path.join(base_dir, "new_diagram")
os.makedirs(diagram_dir, exist_ok=True)

# Data mapped to NEW model names
data = {
    "Evers Baseline": {
        "color": "#3498db",
        "CC": [6.80, 6.20, 6.20, 6.20],
        "FUR": [77.36, 71.62, 63.10, 48.88],
        "LBD": [0.3565, 0.3593, 0.3614, 0.3579]
    },
    "Model 1 (No Fam Mask, No Curr)": {
        "color": "#2ecc71",
        "CC": [6.80, 6.20, 6.20, 6.40],
        "FUR": [76.71, 73.26, 61.71, 50.17],
        "LBD": [0.3636, 0.3613, 0.3603, 0.3648]
    },
    "Model 2 (Fam Mask, No Curr)": {
        "color": "#e74c3c",
        "CC": [6.60, 6.60, 7.00, 6.80],
        "FUR": [84.79, 92.28, 84.70, 79.62],
        "LBD": [0.3498, 0.3434, 0.3433, 0.3424]
    },
    "Model 3 (No Fam Mask, Curr)": {
        "color": "#f39c12",
        "CC": [6.80, 6.20, 6.00, 6.40],
        "FUR": [75.95, 73.76, 58.68, 51.07],
        "LBD": [0.3573, 0.3610, 0.3617, 0.3637]
    },
    "Model 4 (Fam Mask, Curr)": {
        "color": "#8e44ad",
        "CC": [7.00, 6.80, 7.00, 7.20],
        "FUR": [94.74, 92.34, 88.09, 86.89],
        "LBD": [0.3512, 0.3453, 0.3541, 0.3528]
    }
}

families = ['2 Families', '3 Families', '4 Families', '5 Families']
x = np.arange(len(families))
width = 0.15

def create_grouped_bar(metric_key, title, ylabel, filename, ylim=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    offsets = [-2*width, -width, 0, width, 2*width]
    
    for i, (name, metrics) in enumerate(data.items()):
        ax.bar(x + offsets[i], metrics[metric_key], width, label=name, color=metrics["color"], edgecolor='black', linewidth=0.5)
        
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(families)
    
    # Place legend cleanly above bars with a solid white box to avoid bar overlap
    ax.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.11),
        ncol=2,
        frameon=True,
        facecolor='white',
        edgecolor='lightgray',
        framealpha=0.95,
    )
    
    if ylim:
        ax.set_ylim(ylim)
        
    plt.tight_layout()
    plt.savefig(os.path.join(diagram_dir, filename), dpi=200, bbox_inches='tight')
    plt.close()

print("Generating Uniform Benchmark Bar Charts...")
create_grouped_bar("FUR", "Uniform Benchmark: Family Utilization Ratio (FUR)", "FUR (%)", "sec63_fig1_uniform_fur.png", ylim=(0, 110))
create_grouped_bar("CC", "Uniform Benchmark: Container Cost", "Container Cost (Bins)", "sec63_fig2_uniform_cc.png", ylim=(0, 9))
create_grouped_bar("LBD", "Uniform Benchmark: Load Balance Deviation", "Load Balance Deviation (LBD)", "sec63_fig3_uniform_lbd.png", ylim=(0.33, 0.37))

print("\n========================================================")
print("LaTeX Code for Global Summary Table:")
print("========================================================\n")

print(r"""\begin{table}[htbp]
\centering
\caption{Global Average Performance across all Uniform Benchmark Instances ($N=50$, Families=2-5)}
\label{tab:uniform_global_summary}
\begin{tabular}{l c c c}
\toprule
\textbf{Method} & \textbf{Container Cost (Bins)} & \textbf{FUR (\%)} & \textbf{LBD} \\
\midrule""")

for name, metrics in data.items():
    avg_cc = np.mean(metrics["CC"])
    avg_fur = np.mean(metrics["FUR"])
    avg_lbd = np.mean(metrics["LBD"])
    
    # Make Evers Baseline and Model 4 bold to highlight the comparison
    if "Model 4" in name or "Evers" in name:
        print(rf"\textbf{{{name}}} & \textbf{{{avg_cc:.2f}}} & \textbf{{{avg_fur:.2f}\%}} & \textbf{{{avg_lbd:.4f}}} \\")
    else:
        print(rf"{name} & {avg_cc:.2f} & {avg_fur:.2f}\% & {avg_lbd:.4f} \\")

print(r"""\bottomrule
\end{tabular}
\end{table}""")
print("\n========================================================")
print("All done! Check new_diagram/ for the 3 new png files.")
