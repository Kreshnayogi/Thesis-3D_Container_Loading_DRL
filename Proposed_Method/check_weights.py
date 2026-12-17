import torch
import re
from pathlib import Path

def check_fingerprints(model_dir):
    checkpoint_files = list(Path(model_dir).glob("ppo_policy_epoch_*.pth"))
    checkpoint_files.sort(key=lambda x: int(re.search(r'epoch_(\d+)', x.name).group(1)))
    
    for ckpt in checkpoint_files[:3]: # Check first 3
        weights = torch.load(ckpt, map_location='cpu', weights_only=False)
        # Calculate a simple sum of all weights to see if they differ
        fingerprint = sum(p.sum().item() for p in weights.values() if isinstance(p, torch.Tensor))
        print(f"File: {ckpt.name} | Weight Fingerprint: {fingerprint:.6f}")

if __name__ == "__main__":
    check_fingerprints("saved_models_200epoch")
