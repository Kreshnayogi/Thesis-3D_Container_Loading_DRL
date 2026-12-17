import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set plot style for thesis
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 16,
    'axes.titlesize': 18,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14,
    'lines.linewidth': 2
})

# Base directory
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
diagram_dir = os.path.join(base_dir, "new_diagram")
os.makedirs(diagram_dir, exist_ok=True)

# Define models and their paths
models = {
    "Evers Baseline": {
        "train": os.path.join(base_dir, "Evers_Baseline", "saved_models_evers_baseline", "training_metrics.json"),
        "val": os.path.join(base_dir, "Evers_Baseline", "saved_models_evers_baseline", "validation", "validation_results.json"),
        "color": "#3498db",  # Blue
        "style": ":"
    },
    "Model 1 (No Fam Mask, No Curr)": {
        "train": os.path.join(base_dir, "saved_models_model2_300epochs", "training_metrics2.json"),
        "val": os.path.join(base_dir, "saved_models_model2_300epochs", "validation2", "validation_results2.json"),
        "color": "#2ecc71",  # Green
        "style": "--"
    },
    "Model 2 (Fam Mask, No Curr)": {
        "train": os.path.join(base_dir, "saved_models_model1_300epochs", "training_metrics1.json"),
        "val": os.path.join(base_dir, "saved_models_model1_300epochs", "validation1", "validation_results1.json"),
        "color": "#e74c3c",  # Red
        "style": "--"
    },
    "Model 3 (No Fam Mask, Curr)": {
        "train": os.path.join(base_dir, "Proposed_Method_Batched", "saved_models_model4", "training_metrics.json"),
        "val": os.path.join(base_dir, "Proposed_Method_Batched", "saved_models_model4", "validation", "validation_results.json"),
        "color": "#f39c12",  # Orange
        "style": "-"
    },
    "Model 4 (Fam Mask, Curr)": {
        "train": os.path.join(base_dir, "Proposed_Method_Batched", "saved_models_model5", "training_metrics.json"),
        "val": os.path.join(base_dir, "Proposed_Method_Batched", "saved_models_model5", "validation", "validation_results.json"),
        "color": "#8e44ad",  # Purple
        "style": "-"
    }
}

# Load Data
train_data = {}
val_data = {}

for name, paths in models.items():
    if os.path.exists(paths["train"]):
        with open(paths["train"], 'r') as f:
            train_data[name] = json.load(f)
    else:
        print(f"Warning: Missing train data for {name} at {paths['train']}")
        train_data[name] = []
        
    if os.path.exists(paths["val"]):
        with open(paths["val"], 'r') as f:
            val_data[name] = json.load(f)
    else:
        print(f"Warning: Missing val data for {name} at {paths['val']}")
        val_data[name] = []

def smooth(y, box_pts=5):
    if len(y) < box_pts:
        return y
    box = np.ones(box_pts)/box_pts
    y_smooth = np.convolve(y, box, mode='same')
    # Fix the boundaries
    y_smooth[0:box_pts//2] = y[0:box_pts//2]
    y_smooth[-(box_pts//2):] = y[-(box_pts//2):]
    return y_smooth

print("Generating Figure 1: Raw Training Reward")
plt.figure(figsize=(10, 6))
for name in models:
    if train_data[name]:
        epochs = [d["epoch"] for d in train_data[name]]
        rewards = [d["total_reward"] for d in train_data[name]]
        rewards_smooth = smooth(rewards, 7)
        plt.plot(epochs, rewards_smooth, label=name, color=models[name]["color"], linestyle=models[name]["style"])
plt.xlabel("Epoch")
plt.ylabel("Raw Episodic Reward")
plt.title("Raw Episodic Training Rewards (Incomparable due to Curriculum & Scaling)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(diagram_dir, "sec61_fig1_raw_train_reward.png"), dpi=300)
plt.close()

print("Generating Figure 2: Policy Loss")
plt.figure(figsize=(10, 6))
for name in ["Model 2 (Fam Mask, No Curr)", "Model 4 (Fam Mask, Curr)"]:
    if train_data[name]:
        epochs = [d["epoch"] for d in train_data[name]]
        loss = [d["policy_loss"] for d in train_data[name]]
        loss_smooth = smooth(loss, 5)
        plt.plot(epochs, loss_smooth, label=name, color=models[name]["color"], linestyle=models[name]["style"])
plt.xlabel("Epoch")
plt.ylabel("Policy Loss")
plt.title("Policy Loss: Stability of Curriculum vs. Shock of Full Scale")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(diagram_dir, "sec61_fig2_policy_loss.png"), dpi=300)
plt.close()

print("Generating Figure 3: Value Loss")
plt.figure(figsize=(10, 6))
for name in ["Model 2 (Fam Mask, No Curr)", "Model 4 (Fam Mask, Curr)"]:
    if train_data[name]:
        epochs = [d["epoch"] for d in train_data[name]]
        loss = [d["value_loss"] for d in train_data[name]]
        loss_smooth = smooth(loss, 5)
        plt.plot(epochs, loss_smooth, label=name, color=models[name]["color"], linestyle=models[name]["style"])
plt.xlabel("Epoch")
plt.ylabel("Value Loss")
plt.title("Value Loss: Critic Network Predictability")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(diagram_dir, "sec61_fig3_value_loss.png"), dpi=300)
plt.close()


print("Generating Figure 4: Validation Total Reward")
plt.figure(figsize=(10, 6))
for name in models:
    if val_data[name]:
        epochs = [d["epoch"] for d in val_data[name]]
        rewards = [d.get("avg_total_reward", d.get("total_reward")) for d in val_data[name]]
        plt.plot(epochs, rewards, label=name, color=models[name]["color"], linestyle=models[name]["style"], marker='o', markersize=4)
plt.xlabel("Epoch")
plt.ylabel("Average Validation Reward (N=50)")
plt.title("Validation Total Reward Convergence (Deterministic N=50 Benchmark)")
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(diagram_dir, "sec61_fig4_val_reward.png"), dpi=300, bbox_inches='tight')
plt.close()

print("Generating Figure 5: Validation FUR")
plt.figure(figsize=(10, 6))
for name in models:
    if val_data[name]:
        epochs = [d["epoch"] for d in val_data[name]]
        fur = [d.get("avg_family_utilization_ratio", d.get("family_utilization_ratio")) for d in val_data[name]]
        plt.plot(epochs, fur, label=name, color=models[name]["color"], linestyle=models[name]["style"], marker='s', markersize=4)
plt.xlabel("Epoch")
plt.ylabel("Family Utilization Ratio (FUR)")
plt.title("Validation Family Utilization Ratio (Logistical Sorting Metric)")
plt.ylim(0, 1.05)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(diagram_dir, "sec61_fig5_val_fur.png"), dpi=300, bbox_inches='tight')
plt.close()

print("Generating Figure 6: Validation Container Cost")
plt.figure(figsize=(10, 6))
for name in models:
    if val_data[name]:
        epochs = [d["epoch"] for d in val_data[name]]
        cc = [d.get("avg_container_cost", d.get("container_cost")) for d in val_data[name]]
        plt.plot(epochs, cc, label=name, color=models[name]["color"], linestyle=models[name]["style"], marker='^', markersize=4)
plt.xlabel("Epoch")
plt.ylabel("Container Cost (Number of Bins)")
plt.title("Validation Container Cost (Spatial Density Metric)")
plt.ylim(1.5, 6)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(diagram_dir, "sec61_fig6_val_cc.png"), dpi=300, bbox_inches='tight')
plt.close()

print("Generating Figure 7: Validation Load Balance Deviation")
plt.figure(figsize=(10, 6))
for name in models:
    if val_data[name]:
        epochs = [d["epoch"] for d in val_data[name]]
        lbd = [d.get("avg_load_balance_deviation", d.get("load_balance_deviation")) for d in val_data[name]]
        plt.plot(epochs, lbd, label=name, color=models[name]["color"], linestyle=models[name]["style"], marker='x', markersize=4)
plt.xlabel("Epoch")
plt.ylabel("Load Balance Deviation (LBD)")
plt.title("Validation Load Balance Deviation")
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(diagram_dir, "sec61_fig7_val_lbd.png"), dpi=300, bbox_inches='tight')
plt.close()

print("All diagrams generated successfully in the 'new_diagram' folder!")
