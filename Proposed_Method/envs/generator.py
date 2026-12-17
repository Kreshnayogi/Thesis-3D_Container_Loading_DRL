import json
import numpy as np
import random
from typing import List, Dict, Any

class ProblemInstanceGenerator:
    def __init__(self,
                 container_size: tuple = (100, 100, 100),
                 dim_min: int = 10,
                 dim_max: int = 50,
                 weight_min: float = 10.0,
                 weight_max: float = 50.0,
                 family_min: int = 2,
                 family_max: int = 5,
                 max_aspect_ratio: float = 4.0,
                 max_weight_per_container: float = 1000.0):
        """
        Initializes the instance generator as described in the proposal.
        Container size is standardized to 100x100x100.
        Item dimensions (l, w, h) are sampled uniformly but constrained by aspect ratio.
        Item weight (a) is proportionally aligned with its volume to simulate realistic densities.
        Family size F is randomized between family_min and family_max.
        """
        self.container_size = container_size
        self.dim_min = dim_min
        self.dim_max = dim_max
        self.weight_min = weight_min
        self.weight_max = weight_max
        self.family_min = family_min
        self.family_max = family_max
        self.max_aspect_ratio = max_aspect_ratio
        self.max_weight_per_container = max_weight_per_container

    def generate_instance(self, n: int) -> Dict[str, Any]:
        """
        Generates a single problem instance with n items.
        
        Args:
            n (int): Number of items to generate.
            
        Returns:
            Dict[str, Any]: A dictionary containing the generated items and metadata.
        """
        items = []
        
        # Pre-calculate volume bounds to interpolate weight proportionally
        min_vol = self.dim_min ** 3
        max_vol = self.dim_max ** 3
        
        # Generate item dimensions and weights
        for i in range(n):
            valid_dims = False
            while not valid_dims:
                l = random.randint(self.dim_min, self.dim_max)
                w = random.randint(self.dim_min, self.dim_max)
                h = random.randint(self.dim_min, self.dim_max)
                
                # Enforce aspect ratio constraint (e.g., longest side / shortest side <= max_aspect_ratio)
                dims = [l, w, h]
                if max(dims) / min(dims) <= self.max_aspect_ratio:
                    valid_dims = True
            
            # Calculate volume to correlate with weight (density)
            vol = l * w * h
            
            # Linear interpolation of base weight based on volume
            vol_ratio = (vol - min_vol) / (max_vol - min_vol) if max_vol > min_vol else 0.5
            base_weight = self.weight_min + vol_ratio * (self.weight_max - self.weight_min)
            
            # Add density variance (+/- 15%) for realism
            variance = 0.15
            min_w = max(self.weight_min, base_weight * (1.0 - variance))
            max_w = min(self.weight_max, base_weight * (1.0 + variance))
            
            a = random.uniform(min_w, max_w)
            
            items.append({
                'item_id': i,
                'l': l,
                'w': w,
                'h': h,
                'weight': a
            })
            
        # Randomize Family Size F
        F = random.randint(self.family_min, self.family_max)
        
        # Distribute family ID f across Item List using Dirichlet distribution
        # This ensures we have varying proportions for each family
        proportions = np.random.dirichlet(np.ones(F))
        
        # Calculate how many items belong to each family based on proportions
        family_counts = np.round(proportions * n).astype(int)
        
        # Adjust counts to exactly match n items due to rounding errors
        diff = n - sum(family_counts)
        if diff > 0:
            # Add missing counts to a random family
            for _ in range(diff):
                family_counts[random.randint(0, F - 1)] += 1
        elif diff < 0:
            # Subtract excess counts from families that have > 0 items
            for _ in range(abs(diff)):
                valid_indices = [idx for idx, count in enumerate(family_counts) if count > 0]
                if valid_indices:
                    family_counts[random.choice(valid_indices)] -= 1
                    
        # Assign Family IDs
        family_ids = []
        for family_id, count in enumerate(family_counts):
            family_ids.extend([family_id] * count)
            
        # Shuffle family IDs to distribute them randomly across items
        random.shuffle(family_ids)
        
        for i, item in enumerate(items):
            item['family_id'] = family_ids[i]
            
        return {
            'container_size': self.container_size,
            'num_items': n,
            'num_families': F,
            'max_weight_per_container': self.max_weight_per_container,
            'items': items
        }

if __name__ == "__main__":
    # Example usage based on proposal specifics (e.g., N=50 items for Large-Scale Synthetic Evaluation)
    generator = ProblemInstanceGenerator()
    
    # Generate an instance with 50 items
    instance = generator.generate_instance(50)
    
    # Save the full instance to a JSON file for programmatic use
    output_json = "sample_instance.json"
    with open(output_json, "w") as f:
        json.dump(instance, f, indent=4)
        
    # Save a readable summary to a TXT file
    output_txt = "sample_instance.txt"
    with open(output_txt, "w") as f:
        f.write(f"Generated Instance Summary\n")
        f.write(f"==========================\n")
        f.write(f"Container Size: {instance['container_size']}\n")
        f.write(f"Number of Items: {instance['num_items']}\n")
        f.write(f"Number of Families: {instance['num_families']}\n\n")
        f.write(f"Items List:\n")
        for item in instance['items']:
            f.write(f"{item}\n")
            
    print(f"Generation complete!")
    print(f"Data saved to '{output_json}' (structured data) and '{output_txt}' (readable summary).")
