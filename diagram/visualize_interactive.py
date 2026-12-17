import json
import matplotlib.pyplot as plt
import numpy as np
import sys
import argparse

def plot_bin(bin_data, container_size, title):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown', 'tab:pink', 'tab:gray']
    
    L, W, H = container_size
    # Wireframe
    ax.plot([0, L, L, 0, 0], [0, 0, W, W, 0], [0, 0, 0, 0, 0], color='black', alpha=0.3)
    ax.plot([0, L, L, 0, 0], [0, 0, W, W, 0], [H, H, H, H, H], color='black', alpha=0.3)
    ax.plot([0, 0], [0, 0], [0, H], color='black', alpha=0.3)
    ax.plot([L, L], [0, 0], [0, H], color='black', alpha=0.3)
    ax.plot([L, L], [W, W], [0, H], color='black', alpha=0.3)
    ax.plot([0, 0], [W, W], [0, H], color='black', alpha=0.3)

    items = bin_data.get('items', [])
    
    # Sort items from back-bottom to front-top for Matplotlib's painter's algorithm
    # This fixes the depth sorting / floating box issues!
    def sort_key(item):
        x = item.get('position', [item.get('x',0), 0, 0])[0] if 'position' in item else item.get('x', 0)
        y = item.get('position', [0, item.get('y',0), 0])[1] if 'position' in item else item.get('y', 0)
        z = item.get('position', [0, 0, item.get('z',0)])[2] if 'position' in item else item.get('z', 0)
        l, w, h = item['l'], item['w'], item['h']
        return (x + l/2) + (y + w/2) + (z + h/2)
        
    items = sorted(items, key=sort_key)
    
    for item in items:
        if 'position' in item:
            x, y, z = item['position']
        else:
            x, y, z = item['x'], item['y'], item['z']
            
        l, w, h = item['l'], item['w'], item['h']
        fam_id = item.get('family_id', 0)
        
        color = colors[fam_id % len(colors)]
        
        ax.bar3d(x, y, z, l, w, h, color=color, alpha=1.0, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Length (X)')
    ax.set_ylabel('Width (Y)')
    ax.set_zlabel('Height (Z)')
    
    ax.set_xlim(0, L)
    ax.set_ylim(0, W)
    ax.set_zlim(0, H)
    
    fur = bin_data.get('fur', 0.0)
    ax.set_title(f"{title} (FUR: {fur:.2f})\nClick and drag to rotate!")
    
    plt.tight_layout()
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Interactive 3D Packing Visualization")
    parser.add_argument("json_file", help="Path to the JSON packing result file")
    parser.add_argument("--bin", type=int, default=0, help="Which bin ID to visualize interactively")
    args = parser.parse_args()

    with open(args.json_file, 'r') as f:
        data = json.load(f)
        
    container_size = data.get('container_size', [100, 100, 100])
    bins = data.get('bins', [])
    
    if not bins:
        print("No bins found in the JSON file.")
        return
        
    if args.bin < 0 or args.bin >= len(bins):
        print(f"Error: Bin {args.bin} does not exist. (Total bins: {len(bins)})")
        return
        
    b = bins[args.bin]
    title = f"Interactive View - {args.json_file} - Bin {args.bin}"
    print(f"Opening interactive window for {title}...")
    print("Use your mouse to click and drag to rotate the 3D view.")
    plot_bin(b, container_size, title)

if __name__ == "__main__":
    main()
