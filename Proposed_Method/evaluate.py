import os
import argparse
import json
import time
import re
import numpy as np
from pathlib import Path

import torch
from envs.packingEnv import PackingEnv
from envs.generator import ProblemInstanceGenerator
from models.policy import PolicyNetwork
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# --- Device Detection ---
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    _device_label = f"CUDA GPU: {torch.cuda.get_device_name(0)}"
else:
    try:
        import torch_directml
        DEVICE = torch_directml.device(0)
        _device_label = f"DirectML GPU: {torch_directml.device_name(0).strip(chr(0))}"
    except ImportError:
        if torch.backends.mps.is_available():
            DEVICE = torch.device('mps')
            _device_label = "Apple MPS (M-series GPU)"
        else:
            DEVICE = torch.device('cpu')
            _device_label = f"CPU with {os.cpu_count()} threads"

def calculate_thesis_metrics(env):
    active_mask = env.container_height_map.max(axis=(1, 2)) > 0
    K_m = int(active_mask.sum())
    if K_m == 0: return 0.0, 1.0, 0.0, 0.0

    active_mk_state = env.mk_state[active_mask]
    bins_per_family = active_mk_state.sum(axis=0)
    active_families_mask = bins_per_family > 0
    active_families = active_families_mask.sum()
    splits = (bins_per_family[active_families_mask] - 1).sum()
    total_packed_items = len(env.packed_boxes_info)
    total_possible_splits = max(1, total_packed_items - active_families)
    fus = 1.0 - (float(splits) / float(total_possible_splits))

    total_fur = 0.0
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
                total_fur += (max_family_count / num_in_bin)
    
    mean_fur = total_fur / K_m if K_m > 0 else 0.0

    D_norm = np.sqrt((env.container_L/2)**2 + (env.container_W/2)**2 + env.container_H**2)
    g_diff = env.gk_state[active_mask].copy()
    g_diff[:, 0] -= env.container_L / 2.0
    g_diff[:, 1] -= env.container_W / 2.0
    devs = np.linalg.norm(g_diff, axis=1)
    lbd = float((devs / D_norm).mean())

    return float(K_m), float(fus), float(lbd), float(mean_fur)

def test_agent_single_instance(env, policy_net, device, max_steps=500):
    obs, info = env.reset()
    total_reward = 0.0

    container_state = obs['container_state']
    mk_state = obs['mk_state']
    gk_state = obs['gk_state']
    action_mask = info.get('action_mask', None)
    num_active_bins = info.get('num_active_bins', env.max_bins)
    
    for step_num in range(max_steps):
        unpacked_boxes_state = np.zeros((env.max_boxes, 5), dtype=np.float32)
        if env.unpacked_boxes:
            boxes_arr = np.array([[b['l'], b['w'], b['h'], b['weight'], b['family_id']] for b in env.unpacked_boxes], dtype=np.float32)
            unpacked_boxes_state[:len(boxes_arr)] = boxes_arr

        if not env.unpacked_boxes:
            break

        c_T = torch.tensor(container_state, dtype=torch.float32).unsqueeze(0).to(device)
        m_T = torch.tensor(mk_state, dtype=torch.float32).unsqueeze(0).to(device)
        g_T = torch.tensor(gk_state, dtype=torch.float32).unsqueeze(0).to(device)
        u_T = torch.tensor(unpacked_boxes_state, dtype=torch.float32).unsqueeze(0).to(device)
        
        am_T = None
        if action_mask is not None:
            full_mask = np.zeros((env.max_boxes, 2, env.max_bins, env.container_L, env.container_W), dtype=bool)
            full_mask[:action_mask.shape[0]] = action_mask
            full_mask = full_mask.reshape(100, env.max_bins, env.container_L, env.container_W)
            am_T = torch.tensor(full_mask, dtype=torch.bool).unsqueeze(0).to(device)
        
        move_successful = False
        max_retries = 100
        retry_count = 0
        
        last_pos_idx = None
        last_bin_idx = None
        
        while not move_successful and retry_count < max_retries:
            forced_actions = None
            if retry_count > 0 and last_bin_idx is not None and last_pos_idx is not None:
                forced_actions = (last_bin_idx, last_pos_idx, None, None)

            with torch.no_grad():
                action_info, _, _ = policy_net(
                    c_T, u_T, m_T, g_T, 
                    action_mask=am_T, 
                    deterministic_selection=True,
                    num_active_bins=num_active_bins,
                    forced_actions=forced_actions
                )
            
            chosen_bin_idx, chosen_pos_idx, chosen_box_idx, chosen_orient_idx, chosen_pos_coord = action_info
            last_bin_idx = chosen_bin_idx 
            last_pos_idx = chosen_pos_idx 

            act = {
                "position": chosen_pos_coord[0].cpu().tolist(),
                "box_select": chosen_box_idx.item(),
                "orientation": chosen_orient_idx.item()
            }
            
            observation, reward, terminated, truncated, info = env.step(act)

            if info.get('success', False):
                move_successful = True
                total_reward += reward
                container_state = observation['container_state']
                mk_state = observation['mk_state']
                gk_state = observation['gk_state']
                action_mask = info.get('action_mask', None)
                num_active_bins = info.get('num_active_bins', env.max_bins)
            elif terminated or truncated:
                return total_reward, step_num + 1, True
            else:
                bx_slot, ox = chosen_box_idx.item(), chosen_orient_idx.item()
                k, px, py = int(act['position'][0]), int(act['position'][1]), int(act['position'][2])

                full_mask[bx_slot*2 + ox, k, px, py] = False
                
                if not full_mask[:, k, px, py].any():
                    x_start, y_start = (px // 5) * 5, (py // 5) * 5
                    x_end, y_end = x_start + 5, y_start + 5
                    full_mask[:, k, x_start:x_end, y_start:y_end] = False
                    last_pos_idx = None 

                am_T = torch.tensor(full_mask, dtype=torch.bool).unsqueeze(0).to(device)
                retry_count += 1
                continue

        if not move_successful:
            return total_reward, step_num + 1, True
            
        if terminated or truncated:
            break
            
    return total_reward, step_num + 1, False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', type=str, required=True, help='Path to the trained model directory')
    parser.add_argument('--num_instances', type=int, default=1000)
    parser.add_argument('--num_boxes', type=int, default=50)
    parser.add_argument('--max_bins', type=int, default=10)
    parser.add_argument('--strict_mask', action='store_true', help='Force strict family mask on')
    args = parser.parse_args()

    print(f"=== Testing Running on {_device_label} ===")

    # --- 1. Persist Test Instances ---
    script_dir = Path(__file__).resolve().parent
    instance_file = script_dir / "test_instances.json"
    
    if instance_file.exists():
        print(f"Loading existing test instances from {instance_file}...")
        with open(instance_file, "r") as f:
            test_instances = json.load(f)
        print(f"✓ Loaded {len(test_instances)} test instances.")
    else:
        print(f"Generating {args.num_instances} new test instances...")
        generator = ProblemInstanceGenerator(container_size=(100, 100, 100), dim_min=10, dim_max=50)
        test_instances = [generator.generate_instance(args.num_boxes) for _ in range(args.num_instances)]
        with open(instance_file, "w") as f:
            json.dump(test_instances, f)
        print(f"✓ Instances saved to {instance_file}")

    # --- 2. Setup Model ---
    model_dir_path = Path(args.model_dir)
    checkpoint_files = list(model_dir_path.glob("ppo_policy_epoch_*.pth"))
    if not checkpoint_files:
        print(f"Error: No policy checkpoints found in {model_dir_path}")
        return
        
    # Auto-select the latest epoch
    latest_ckpt = max(checkpoint_files, key=lambda x: int(re.search(r'epoch_(\d+)', x.name).group(1)))
    
    policy_net = PolicyNetwork(cont_original_dim_l=100, cont_original_dim_w=100).to(DEVICE)
    policy_net.load_state_dict(torch.load(latest_ckpt, map_location=DEVICE, weights_only=False))
    policy_net.eval()
    print(f"Loaded policy model from {latest_ckpt}")

    # Auto-detect strict mask
    strict_mask_val = args.strict_mask or ("model1" in args.model_dir.lower()) or ("model5" in args.model_dir.lower())

    # Evaluation Phase Parameters
    eval_phi_cost = 1.0
    eval_phi_fam = 5.0
    eval_phi_bal = 10.0

    print(f"=== Evaluation Configuration ===")
    print(f"Total Instances: {len(test_instances)}")
    print(f"Strict Family Mask: {strict_mask_val}")
    print(f"phi_cost: {eval_phi_cost} | phi_fam: {eval_phi_fam} | phi_bal: {eval_phi_bal}")
    print(f"================================")

    detailed_results = []
    
    total_time = 0.0

    # --- 3. Setup Output Directory and JSON (before the loop for crash-safety) ---
    eval_dir = model_dir_path / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    instances_file = eval_dir / "evaluation_instances.json"
    print(f"Writing results incrementally to: {instances_file}")

    for idx, inst in enumerate(test_instances):
        # Support both old/new format
        if isinstance(inst, dict) and 'items' in inst:
            boxes = inst['items']
            max_w = inst.get('max_weight_per_container', 1000.0)
        else:
            boxes = inst
            max_w = 1000.0
            
        env = PackingEnv(container_dims=(100, 100, 100), initial_boxes=boxes, max_bins=args.max_bins, max_families=5, max_weight_per_container=max_w)
        
        # Set Phase 5 strictness before reset!
        env.phi_cost, env.phi_fam, env.phi_bal, env.strict_family_mask = eval_phi_cost, eval_phi_fam, eval_phi_bal, strict_mask_val
        env.curriculum_limit = 50

        start_time = time.time()
        
        total_reward, num_steps, is_stuck = test_agent_single_instance(env, policy_net, DEVICE)
        
        end_time = time.time()
        inference_time = end_time - start_time
        total_time += inference_time
        
        k_m, fus, lbd, mean_fur = calculate_thesis_metrics(env)
        
        row = {
            "instance_id": idx,
            "total_reward": float(total_reward),
            "num_steps": int(num_steps),
            "inference_time_sec": float(inference_time),
            "container_cost": float(k_m),
            "family_unity_score": float(fus),
            "family_utilization_ratio": float(mean_fur),
            "load_balance_deviation": float(lbd),
            "stuck": is_stuck
        }
        # Write incrementally to disk after each instance (crash-safe)
        detailed_results.append(row)
        with open(instances_file, "w") as f:
            json.dump(detailed_results, f, indent=2)
        
        if (idx + 1) % 10 == 0:
            avg_time = total_time / (idx + 1)
            print(f"Processed {idx+1}/{len(test_instances)} | Avg Time/Inst: {avg_time:.3f}s")


    # --- 4. Compute Summaries and Save ---
    summary = {
        "num_instances_tested": len(detailed_results),
        "avg_total_reward": np.mean([r["total_reward"] for r in detailed_results]),
        "avg_inference_time_sec": np.mean([r["inference_time_sec"] for r in detailed_results]),
        "avg_container_cost": np.mean([r["container_cost"] for r in detailed_results]),
        "avg_family_unity_score": np.mean([r["family_unity_score"] for r in detailed_results]),
        "avg_family_utilization_ratio": np.mean([r["family_utilization_ratio"] for r in detailed_results]),
        "avg_load_balance_deviation": np.mean([r["load_balance_deviation"] for r in detailed_results])
    }
    
    print("\n" + "="*40)
    print("      FINAL EVALUATION METRICS")
    print("="*40)
    print(f"Avg Total Reward:       {summary['avg_total_reward']:.2f}")
    print(f"Avg Inference Time (s): {summary['avg_inference_time_sec']:.3f}")
    print(f"Avg Containers Used:    {summary['avg_container_cost']:.2f}")
    print(f"Avg Family Unity (FUS): {summary['avg_family_unity_score']:.2%}")
    print(f"Avg Family Util (FUR):  {summary['avg_family_utilization_ratio']:.2%}")
    print(f"Avg Load Deviation:     {summary['avg_load_balance_deviation']:.4f}")
    print("="*40)
    
    # Save Summary as JSON
    summary_path = eval_dir / "evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
            
    print(f"Saved summary to: {summary_path}")
    print(f"Saved instances to: {instances_file}")

if __name__ == "__main__":
    main()
