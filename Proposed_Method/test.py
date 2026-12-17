import os
import random
import argparse
import yaml
import json
import numpy as np
from torch import optim
import torch.nn.functional as F
from envs.packingEnv import *
from models.policy import *
from models.value import *

# --- Device Detection ---
# Priority: CUDA (NVIDIA) > DirectML (AMD/Intel on Windows) > MPS (Apple) > CPU
if torch.cuda.is_available():
    device = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    _device_label = f"CUDA GPU: {torch.cuda.get_device_name(0)}"
    DEVICE_STR = "cuda:0"
else:
    try:
        import torch_directml
        device = torch_directml.device(0)
        _device_label = f"DirectML GPU: {torch_directml.device_name(0).strip(chr(0))}"
        DEVICE_STR = "privateuseone:0"
    except ImportError:
        if torch.backends.mps.is_available():
            device = torch.device('mps')
            _device_label = "Apple MPS (M-series GPU)"
            DEVICE_STR = "mps"
        else:
            device = torch.device('cpu')
            _device_label = f"CPU with {os.cpu_count()} threads"
            DEVICE_STR = "cpu"

print(f"Testing running on {_device_label}")

def save_packing_results(env, metrics, filename='packing_results.json', inference_time=None):
    k_m, fus, lbd, fur, total_reward = metrics
    unique_families = set()
    for box in env.packed_boxes_info:
        unique_families.add(box['dict']['family_id'])
    for box in env.unpacked_boxes:
        unique_families.add(box['family_id'])

    result = {
        "summary": {
            "total_reward": float(total_reward),
            "containers_used": int(k_m),
            "family_unity_fus": float(fus),
            "family_util_fur": fur,
            "load_deviation_lbd": float(lbd),
            "inference_time": float(inference_time) if inference_time is not None else 0.0
        },
        "container_size": [env.container_L, env.container_W, env.container_H],
        "num_items": len(env.packed_boxes_info) + len(env.unpacked_boxes),
        "num_families": len(unique_families),
        "bins": [],
        "unpacked_items": []
    }
    
    bins_data = {}
    for box in env.packed_boxes_info:
        bin_id = box['bin']
        if bin_id not in bins_data:
            bins_data[bin_id] = []
            
        b_dict = box['dict']
        bins_data[bin_id].append({
            "item_id": b_dict['item_id'],
            "l": box['oriented_dims'][0],
            "w": box['oriented_dims'][1],
            "h": box['oriented_dims'][2],
            "weight": b_dict['weight'],
            "family_id": b_dict['family_id'],
            "position": list(box['pos'])
        })
        
    for bin_id in sorted(bins_data.keys()):
        bin_items = bins_data[bin_id]
        # Calculate per-bin FUR (Purity)
        f_counts = {}
        for item in bin_items:
            f_id = item['family_id']
            f_counts[f_id] = f_counts.get(f_id, 0) + 1
        max_f = max(f_counts.values())
        bin_fur = max_f / len(bin_items)

        gx, gy, gz = env.gk_state[bin_id]

        result["bins"].append({
            "bin_id": bin_id,
            "fur": float(bin_fur),
            "cog": [float(gx), float(gy), float(gz)],
            "items": bin_items
        })
        
    for box in env.unpacked_boxes:
        result["unpacked_items"].append({
            "item_id": box['item_id'],
            "l": box['l'],
            "w": box['w'],
            "h": box['h'],
            "weight": box['weight'],
            "family_id": box['family_id']
        })
        
    with open(filename, 'w') as f:
        json.dump(result, f, indent=4)
    print(f"Packing results saved to {filename}")

def calculate_thesis_metrics(env):
    """Calculates official thesis metrics: Bin count, Family Unity, and Load Deviation."""
    active_mask = env.container_height_map.max(axis=(1, 2)) > 0
    K_m = int(active_mask.sum())
    
    if K_m == 0:
        return 0.0, 1.0, 0.0

    # 1. Family Unity Score (FUS)
    active_mk_state = env.mk_state[active_mask]
    bins_per_family = active_mk_state.sum(axis=0)
    active_families_mask = bins_per_family > 0
    active_families = active_families_mask.sum()
    splits = (bins_per_family[active_families_mask] - 1).sum()
    total_packed_items = len(env.packed_boxes_info)
    total_possible_splits = max(1, total_packed_items - active_families)
    fus = 1.0 - (float(splits) / float(total_possible_splits))

    # 2. Family Unity Ratio (FUR) - From Erbayrak et al. (2021)
    # FUR = Per-bin purity (Max items of one family / Total items in bin)
    furs = []
    for b_idx in range(env.max_bins):
        if active_mask[b_idx]:
            items_in_bin = [b for b in env.packed_boxes_info if b['bin'] == b_idx]
            num_in_bin = len(items_in_bin)
            if num_in_bin > 0:
                f_counts = {}
                for item in items_in_bin:
                    f_id = item['dict']['family_id']
                    f_counts[f_id] = f_counts.get(f_id, 0) + 1
                max_family_count = max(f_counts.values())
                furs.append(float(max_family_count / num_in_bin))
            else:
                furs.append(0.0)

    # 3. Load Balance Deviation (LBD)
    D_norm = np.sqrt((env.container_L/2)**2 + (env.container_W/2)**2 + env.container_H**2)
    g_diff = env.gk_state[active_mask].copy()
    g_diff[:, 0] -= env.container_L / 2.0
    g_diff[:, 1] -= env.container_W / 2.0
    devs = np.linalg.norm(g_diff, axis=1)
    lbd = float((devs / D_norm).mean())

    return float(K_m), float(fus), float(lbd), furs

def test_agent(env, policy_net, max_steps=500, device=device):
    import time
    start_time = time.time()
    obs, info = env.reset()
    total_reward = 0

    # 1. Initialize State Logic (Vectorized like train.py)
    container_state = obs['container_state']
    mk_state = obs['mk_state']
    gk_state = obs['gk_state']
    action_mask = info.get('action_mask', None)
    num_active_bins = info.get('num_active_bins', env.max_bins)
    
    for step_num in range(max_steps):
        # --- Update Unpacked State (Just like train.py) ---
        unpacked_boxes_state = np.zeros((env.max_boxes, 5), dtype=np.float32)
        if env.unpacked_boxes:
            boxes_arr = np.array([[b['l'], b['w'], b['h'], b['weight'], b['family_id']] for b in env.unpacked_boxes], dtype=np.float32)
            unpacked_boxes_state[:len(boxes_arr)] = boxes_arr

        if not env.unpacked_boxes:
            print(f"\n  [Success] All boxes packed in {step_num} steps!")
            break

        # Convert to tensors
        c_T = torch.tensor(container_state, dtype=torch.float32).unsqueeze(0).to(device)
        m_T = torch.tensor(mk_state, dtype=torch.float32).unsqueeze(0).to(device)
        g_T = torch.tensor(gk_state, dtype=torch.float32).unsqueeze(0).to(device)
        u_T = torch.tensor(unpacked_boxes_state, dtype=torch.float32).unsqueeze(0).to(device)
        
        # 2. Map Action Mask (Positional Padding like train.py)
        am_T = None
        if action_mask is not None:
            # Match train.py exactly: Just pad to max_boxes
            full_mask = np.zeros((env.max_boxes, 2, env.max_bins, env.container_L, env.container_W), dtype=bool)
            full_mask[:action_mask.shape[0]] = action_mask
            
            # Flatten 50x2 into 100 for Policy
            full_mask = full_mask.reshape(100, env.max_bins, env.container_L, env.container_W)
            
            # --- DEBUG: Check mask visibility ---
            for b in range(env.max_bins):
                num_valid = full_mask[:, b, :, :].sum()
                if num_valid > 0 or b < 2:
                    print(f"    [Debug] Bin {b} has {num_valid} valid actions.")
            
            am_T = torch.tensor(full_mask, dtype=torch.bool).unsqueeze(0).to(device)
        
        # --- Action Selection Loop ---
        move_successful = False
        max_retries = 100
        retry_count = 0
        
        last_pos_idx = None
        last_bin_idx = None
        while not move_successful and retry_count < max_retries:
            # --- STURDY BIN & LOCATION: Force AI to stay at the same spot ---
            forced_actions = None
            if retry_count > 0 and last_bin_idx is not None and last_pos_idx is not None:
                # Tuple format: (bin, pos, box, orient)
                # We lock the Bin AND Position so the AI must change the Box!
                forced_actions = (last_bin_idx, last_pos_idx, None, None)

            with torch.no_grad():
                action_info, _, all_probs = policy_net(
                    c_T, u_T, m_T, g_T, 
                    action_mask=am_T, 
                    deterministic_selection=True,
                    num_active_bins=num_active_bins,
                    forced_actions=forced_actions
                )
            
            chosen_bin_idx, chosen_pos_idx, chosen_box_idx, chosen_orient_idx, chosen_pos_coord = action_info
            last_bin_idx = chosen_bin_idx # Remember bin for retry
            last_pos_idx = chosen_pos_idx # Remember pos for retry
            bin_probs, pos_probs, box_probs, orient_probs = all_probs

            # --- TOP-MOVES RADAR: See the AI's favorites ---
            p_probs = pos_probs[0].detach().cpu().numpy()
            top_3_probs = np.sort(p_probs)[-3:][::-1]
            chosen_conf = p_probs[chosen_pos_idx.item()]
            print(f"    [Radar] Chosen Conf: {chosen_conf*100:.1f}% | Top 3 Probs: [{', '.join([f'{p*100:.1f}%' for p in top_3_probs])}]")

            act = {
                "position": chosen_pos_coord[0].cpu().tolist(),
                "box_select": chosen_box_idx.item(),
                "orientation": chosen_orient_idx.item()
            }
            
            observation, reward, terminated, truncated, info = env.step(act)

            if info.get('success', False):
                move_successful = True
                num_left = len(env.unpacked_boxes)
                print(f"  [Step {step_num+1}] Packed Box {chosen_box_idx.item()} at {act['position']} | Reward: {reward:.6f} | Left: {num_left}")
                # --- Update the state for the NEXT step ---
                container_state = observation['container_state']
                mk_state = observation['mk_state']
                gk_state = observation['gk_state']
                action_mask = info.get('action_mask', None)
                num_active_bins = info.get('num_active_bins', env.max_bins)
            elif terminated or truncated:
                print(f"\n  [Terminated] Environment stopped (likely stuck) at Step {step_num+1}")
                return 
            else:
                # Mask out the failed move and retry
                bx_slot, ox = chosen_box_idx.item(), chosen_orient_idx.item()
                k, px, py = int(act['position'][0]), int(act['position'][1]), int(act['position'][2])

                # --- SURGICAL MASKING ---
                # We only mask the SINGLE failed box/orientation at this coordinate.
                full_mask[bx_slot*2 + ox, k, px, py] = False
                
                # --- PATCH-LEVEL EXHAUSTION ---
                # Your model picks a 5x5 patch and ALWAYS lands on its top-left pixel.
                # If that top-left pixel is a Graveyard (nothing fits), the WHOLE patch
                # is effectively useless to the AI. We must mask the 5x5 area.
                if not full_mask[:, k, px, py].any():
                    print(f"    [Patch-Escape] Coordinate {px},{py} is dead. Masking entire 5x5 patch...")
                    x_start, y_start = (px // 5) * 5, (py // 5) * 5
                    x_end, y_end = x_start + 5, y_start + 5
                    full_mask[:, k, x_start:x_end, y_start:y_end] = False
                    last_pos_idx = None # Release the force!

                # Re-upload to GPU
                am_T = torch.tensor(full_mask, dtype=torch.bool).unsqueeze(0).to(device)

                retry_count += 1
                print(f"  [Retry {retry_count}] Declined Box {bx_slot} at Bin {k} [{px}, {py}]. Re-planning...")
                continue

        if not move_successful:
            print(f"\n  [Failure] Agent could not find a valid move after {max_retries} attempts at Step {step_num+1}.")
            break

        total_reward += reward
        if terminated or truncated:
            break
            
    inference_time = time.time() - start_time

    # --- Final Thesis Metrics Reporting ---
    k_m, fus, lbd, furs = calculate_thesis_metrics(env)
    
    print("\n" + "="*40)
    print("      FINAL THESIS METRICS")
    print("="*40)
    print(f"Inference Time:     {inference_time:.3f} s")
    print(f"Total Reward:       {total_reward:.2f}")
    print(f"Containers Used:    {int(k_m)}")
    print(f"Family Unity (FUS): {fus:.2%}")
    fur_str = ", ".join([f"{f:.2%}" for f in furs])
    print(f"Family Util (FUR):  [{fur_str}]")
    print(f"Avg. Load Deviation (LBD): {lbd:.4f}")
    print("-" * 40)
    print("      DETAILED CONTAINER ANALYSIS")
    print("-" * 40)
    
    # Detailed Center of Gravity and Purity Reporting
    active_mask = env.container_height_map.max(axis=(1, 2)) > 0
    for b_idx in range(env.max_bins):
        if active_mask[b_idx]:
            gx, gy, gz = env.gk_state[b_idx]
            
            # Calculate per-bin FUR (Purity)
            items_in_bin = [b for b in env.packed_boxes_info if b['bin'] == b_idx]
            num_in_bin = len(items_in_bin)
            bin_fur = 0.0
            if num_in_bin > 0:
                f_counts = {}
                for item in items_in_bin:
                    f_id = item['dict']['family_id']
                    f_counts[f_id] = f_counts.get(f_id, 0) + 1
                max_f = max(f_counts.values())
                bin_fur = max_f / num_in_bin

            print(f"Container {b_idx}: CoG=({gx:.2f}, {gy:.2f}, {gz:.2f}) | FUR: {bin_fur:.1%}")
    print("="*40 + "\n")

    # Save results including the new metrics
    output_filename = args.output if hasattr(args, 'output') and args.output else 'packing_results.json'
    save_packing_results(env, (k_m, fus, lbd, furs, total_reward), filename=output_filename, inference_time=inference_time)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test a trained agent in the packing environment.")
    parser.add_argument('--config', type=str, help='Path to YAML config file')
    parser.add_argument('--length', type=int, default=100, help='Length of the container')
    parser.add_argument('--width', type=int, default=100, help='Width of the container')
    parser.add_argument('--num_boxes', type=int, default=50, help='Number of boxes to sample')
    parser.add_argument('--max_bins', type=int, default=10, help='Maximum simultaneous bins to test with')
    parser.add_argument('--policy_model_path', type=str, required=True, help='Path to the trained policy model.')
    parser.add_argument('--test_file', type=str, default=None, help='Path to a JSON file containing fixed test instances.')
    parser.add_argument('--strict_mask', action='store_true', help='Force strict family mask on')
    parser.add_argument('--output', type=str, default='packing_results.json', help='Path to save the output JSON')
    args = parser.parse_args()

    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        for key, value in config.items():
            setattr(args, key, value)

    if args.test_file:
        with open(args.test_file, 'r') as f:
            instance = json.load(f)
        boxes = instance['items']
        L, W, H = instance['container_size']
        container_dims = (L, W, H)
        print(f"Loaded test instance from {args.test_file} with {len(boxes)} items.")
    else:
        container_dims = (args.length, args.width, 100)
        L, W, H = container_dims
        from envs.generator import ProblemInstanceGenerator
        generator = ProblemInstanceGenerator(container_size=(L, W, 100), dim_min=10, dim_max=min(50, min(L, W)))
        instance = generator.generate_instance(args.num_boxes)
        boxes = instance['items']
        print(f"Generated {len(boxes)} random items.")

    env = PackingEnv(container_dims=container_dims, initial_boxes=boxes, max_bins=args.max_bins, max_families=5, render_mode=None)
    
    # Auto-detect strict mask based on model path
    strict_mask_val = args.strict_mask or ("model1" in args.policy_model_path.lower())

    # Enable testing phase parameters
    env.phi_cost, env.phi_fam, env.phi_bal, env.strict_family_mask = 1.0, 5.0, 10.0, strict_mask_val
    env.test_mode = True

    print(f"=== Test Configuration ===")
    print(f"Strict Family Mask: {strict_mask_val}")
    print(f"phi_cost: {env.phi_cost} | phi_fam: {env.phi_fam} | phi_bal: {env.phi_bal}")
    print(f"==========================")

    # Device is already defined at the top as torch_directml.device()
    policy_net = PolicyNetwork(cont_original_dim_l=L, cont_original_dim_w=W).to(device)
    
    if os.path.exists(args.policy_model_path):
        policy_net.load_state_dict(torch.load(args.policy_model_path, map_location=DEVICE_STR, weights_only=False))
        print("Loaded trained model weights.")
    else:
        print("Warning: Model path not found. Testing with untrained weights.")
        
    policy_net.eval()
    test_agent(env, policy_net, device=device)