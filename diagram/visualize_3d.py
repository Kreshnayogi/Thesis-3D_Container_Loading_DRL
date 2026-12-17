import json
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
import argparse

def plot_bin(bin_data, container_size, title, output_path):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Define a color palette for different families
    # We use a mix of distinct colors for families 0 to 4
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown', 'tab:pink', 'tab:gray']
    
    # Draw container boundaries
    L, W, H = container_size
    # Plotting wireframe for the container
    # Bottom
    ax.plot([0, L, L, 0, 0], [0, 0, W, W, 0], [0, 0, 0, 0, 0], color='black', alpha=0.3)
    # Top
    ax.plot([0, L, L, 0, 0], [0, 0, W, W, 0], [H, H, H, H, H], color='black', alpha=0.3)
    # Pillars
    ax.plot([0, 0], [0, 0], [0, H], color='black', alpha=0.3)
    ax.plot([L, L], [0, 0], [0, H], color='black', alpha=0.3)
    ax.plot([L, L], [W, W], [0, H], color='black', alpha=0.3)
    ax.plot([0, 0], [W, W], [0, H], color='black', alpha=0.3)

    items = bin_data.get('items', [])
    for item in items:
        # Some JSONs have 'position', some have 'x', 'y', 'z'
        if 'position' in item:
            x, y, z = item['position']
        else:
            x, y, z = item['x'], item['y'], item['z']
            
        l, w, h = item['l'], item['w'], item['h']
        fam_id = item.get('family_id', 0)
        
        color = colors[fam_id % len(colors)]
        
        # Plot the box using bar3d
        ax.bar3d(x, y, z, l, w, h, color=color, alpha=0.7, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Length (X)')
    ax.set_ylabel('Width (Y)')
    ax.set_zlabel('Height (Z)')
    
    ax.set_xlim(0, L)
    ax.set_ylim(0, W)
    ax.set_zlim(0, H)
    
    ax.set_title(title)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Saved visualization to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize 3D Packing from JSON")
    parser.add_argument("json_file", help="Path to the JSON packing result file")
    parser.add_argument("--outdir", default=".", help="Output directory for PNGs")
    parser.add_argument("--prefix", default="model_vis", help="Prefix for the output PNG files")
    args = parser.parse_args()

    with open(args.json_file, 'r') as f:
        data = json.load(f)
        
    container_size = data.get('container_size', [100, 100, 100])
    bins = data.get('bins', [])
    
    if not bins:
        print("No bins found in the JSON file.")
        return
        
    for idx, b in enumerate(bins):
        # We only plot up to 4 bins to avoid spamming images if it's huge
        if idx >= 6:
            print(f"Skipping bin {idx} (only visualizing first 6 bins)")
            continue
            
        out_path = os.path.join(args.outdir, f"{args.prefix}_bin_{idx}.png")
        fur = b.get('fur', 0.0)
        title = f"{args.prefix} - Bin {idx} (FUR: {fur:.2f})"
        plot_bin(b, container_size, title, out_path)


if __name__ == "__main__":
    main()
