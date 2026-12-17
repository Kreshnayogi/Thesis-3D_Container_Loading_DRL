import os
import sys
import json
import matplotlib.pyplot as plt

# Import the 3D rendering logic directly from your existing visualization script
from visualize_grid import plot_cube

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Map the model names to the JSON files we just generated
    files = [
        ('Evers Baseline', 'evers_uniform.json'), 
        ('Model 1 (No Mask, No Curr)', 'm1_uniform.json'), 
        ('Model 2 (Mask, No Curr)', 'm2_uniform.json'), 
        ('Model 3 (No Mask, Curr)', 'm3_uniform.json'), 
        ('Model 4 (Mask, Curr)', 'm4_uniform.json')
    ]
    
    # 5 colors for 5 families
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']
    
    # Load data
    data_dict = {}
    for name, filename in files:
        path = os.path.join(base_dir, filename)
        if os.path.exists(path):
            with open(path) as f:
                data_dict[name] = json.load(f)['bins']
        else:
            print(f"Warning: {filename} not found.")
    
    max_bins = max([len(b) for b in data_dict.values()], default=0)
    
    # Increase the width to 25 to comfortably fit 5 columns
    fig = plt.figure(figsize=(25, 5 * max_bins))
    
    for col, (name, _) in enumerate(files):
        for row in range(max_bins):
            ax = fig.add_subplot(max_bins, len(files), row * len(files) + col + 1, projection='3d')
            
            if row == 0:
                ax.set_title(name, fontsize=20, fontweight='bold', pad=15)
            if col == 0:
                ax.text2D(-0.1, 0.5, f"Container {row+1}", transform=ax.transAxes, 
                          rotation='vertical', va='center', ha='center', fontsize=20, fontweight='bold')
                          
            if row < len(data_dict.get(name, [])):
                plot_cube(ax, data_dict[name][row], [100, 100, 100], colors)
            else:
                ax.axis('off')
                
    plt.tight_layout()
    
    out_dir = os.path.join(os.path.dirname(base_dir), "new_diagram")
    os.makedirs(out_dir, exist_ok=True)
    output_path = os.path.join(out_dir, "visualize_grid_uniform.png")
    
    plt.savefig(output_path, dpi=300)
    print(f"Successfully generated full uniform grid at: {output_path}")

if __name__ == "__main__":
    main()
