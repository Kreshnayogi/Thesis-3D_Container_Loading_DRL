import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import json

def plot_cube(ax, pos, size, color, alpha=0.8):
    """Helper to draw a 3D box."""
    x, y, z = pos
    dx, dy, dz = size
    
    # Define the 8 vertices of the cube
    xx = [x, x, x+dx, x+dx, x, x, x+dx, x+dx]
    yy = [y, y+dy, y+dy, y, y, y+dy, y+dy, y]
    zz = [z, z, z, z, z+dz, z+dz, z+dz, z+dz]
    
    # Define the 6 faces
    faces = [
        [0, 1, 2, 3], [4, 5, 6, 7], # bottom, top
        [0, 1, 5, 4], [2, 3, 7, 6], # sides
        [0, 3, 7, 4], [1, 2, 6, 5]  # sides
    ]
    
    verts = []
    for face in faces:
        verts.append([(xx[i], yy[i], zz[i]) for i in face])
        
    poly = Poly3DCollection(verts, facecolors=color, linewidths=0.5, edgecolors='black', alpha=alpha)
    ax.add_collection3d(poly)

def visualize_packing(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    bins = data['bins']
    container_size = data['container_size']
    num_bins = len(bins)
    
    # Create a nice color palette for families
    colors = ['#FF4B4B', '#4B79FF', '#4BFF4B', '#FFD700', '#FF4BFF', '#00FFFF', '#FFA500']
    
    fig = plt.figure(figsize=(15, 5 * num_bins))
    
    for i, bin_data in enumerate(bins):
        ax = fig.add_subplot(num_bins, 1, i+1, projection='3d')
        ax.set_title(f"Bin {bin_data['bin_id']} | FUR: {bin_data['fur']:.2%}")
        
        # Draw container boundaries
        ax.set_xlim(0, container_size[0])
        ax.set_ylim(0, container_size[1])
        ax.set_zlim(0, container_size[2])
        
        for item in bin_data['items']:
            color = colors[item['family_id'] % len(colors)]
            plot_cube(ax, item['position'], (item['l'], item['w'], item['h']), color)
            
        ax.set_xlabel('L')
        ax.set_ylabel('W')
        ax.set_zlabel('H')
        
    plt.tight_layout()
    plt.savefig("packing_visualization.png", dpi=300)
    print("✓ Visualization saved to packing_visualization.png")
    plt.show()

import sys
import os

if __name__ == "__main__":
    # 1. Check command line arguments first
    if len(sys.argv) > 1:
        target_file = sys.argv[1]
        if os.path.exists(target_file):
            visualize_packing(target_file)
            sys.exit(0)
        else:
            print(f"Error: File '{target_file}' not found.")
            sys.exit(1)

    # 2. Check for the standard results file in different locations
    possible_paths = [
        'Proposed_Method_Batched/packing_results.json',
        'packing_results.json'
    ]
    
    found = False
    for path in possible_paths:
        if os.path.exists(path):
            print(f"Loading results from: {path}")
            visualize_packing(path)
            found = True
            break
            
    # 3. Fallback to Example Data if nothing else is found
    if not found:
        print("No results file found. Generating example visualization...")
        example_data = {
        "summary": {
            "total_reward": -14.560424946876525,
            "containers_used": 3,
            "family_unity_fus": 0.8444444444444444,
            "family_util_fur": 0.46296296296296297,
            "load_deviation_lbd": 0.2958846642299843
        },
        "container_size": [100, 100, 100],
        "num_items": 50,
        "num_families": 5,
        "bins": [
            {
                "bin_id": 0,
                "fur": 0.4444444444444444,
                "items": [
                    {"item_id": 47, "l": 10, "w": 11, "h": 21, "family_id": 0, "position": [90.0, 85.0, 0.0]},
                    {"item_id": 30, "l": 10, "w": 13, "h": 31, "family_id": 0, "position": [80.0, 85.0, 0.0]},
                    {"item_id": 16, "l": 21, "w": 12, "h": 41, "family_id": 0, "position": [75.0, 85.0, 31.0]},
                    {"item_id": 29, "l": 24, "w": 14, "h": 13, "family_id": 3, "position": [70.0, 85.0, 72.0]},
                    {"item_id": 35, "l": 39, "w": 12, "h": 10, "family_id": 0, "position": [60.0, 85.0, 85.0]},
                    {"item_id": 6, "l": 21, "w": 14, "h": 42, "family_id": 0, "position": [75.0, 70.0, 0.0]},
                    {"item_id": 48, "l": 10, "w": 30, "h": 35, "family_id": 2, "position": [90.0, 55.0, 42.0]},
                    {"item_id": 34, "l": 13, "w": 25, "h": 38, "family_id": 3, "position": [75.0, 60.0, 42.0]},
                    {"item_id": 25, "l": 21, "w": 19, "h": 19, "family_id": 3, "position": [70.0, 65.0, 80.0]},
                    {"item_id": 13, "l": 24, "w": 17, "h": 50, "family_id": 1, "position": [35.0, 80.0, 0.0]},
                    {"item_id": 33, "l": 13, "w": 31, "h": 19, "family_id": 0, "position": [45.0, 65.0, 50.0]},
                    {"item_id": 22, "l": 25, "w": 18, "h": 18, "family_id": 0, "position": [40.0, 65.0, 69.0]},
                    {"item_id": 9, "l": 35, "w": 14, "h": 36, "family_id": 3, "position": [55.0, 45.0, 0.0]},
                    {"item_id": 5, "l": 22, "w": 21, "h": 27, "family_id": 0, "position": [65.0, 35.0, 36.0]},
                    {"item_id": 18, "l": 33, "w": 14, "h": 28, "family_id": 2, "position": [60.0, 40.0, 63.0]},
                    {"item_id": 1, "l": 13, "w": 48, "h": 12, "family_id": 3, "position": [45.0, 50.0, 87.0]},
                    {"item_id": 8, "l": 35, "w": 15, "h": 39, "family_id": 3, "position": [65.0, 15.0, 0.0]},
                    {"item_id": 12, "l": 22, "w": 31, "h": 43, "family_id": 0, "position": [70.0, 0.0, 39.0]}
                ]
            }
        ]
        }
        
        with open('visualize_example.json', 'w') as f:
            json.dump(example_data, f)
            
        visualize_packing('visualize_example.json')
