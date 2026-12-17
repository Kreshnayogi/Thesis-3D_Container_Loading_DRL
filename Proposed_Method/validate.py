import os
import gc
import json
import torch
import numpy as np
import argparse
import re
import concurrent.futures
import matplotlib.pyplot as plt
from pathlib import Path
from envs.packingEnv import PackingEnv
from envs.generator import ProblemInstanceGenerator
from models.policy import PolicyNetwork
import warnings

# Suppress annoying DML fallback user warnings
warnings.filterwarnings("ignore", category=UserWarning)

# --- Device Detection ---
# Priority: CUDA (NVIDIA) > DirectML (AMD/Intel on Windows) > MPS (Apple) > CPU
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

print(f"Validation running on {_device_label}")

try:
    torch.set_num_threads(os.cpu_count())
    torch.set_num_interop_threads(os.cpu_count())
except RuntimeError:
    pass  # Already set if imported multiple times

def calculate_metrics(env):
    """Calculate the core thesis metrics for a finished environment."""
    active_mask = env.container_height_map.max(axis=(1, 2)) > 0
    K_m = active_mask.sum()
    
    if K_m == 0:
        return 0, 1.0, 0.0, 0.0

    # 1. Family Unity Score (FUS)
    active_mk_state = env.mk_state[active_mask]
    bins_per_family = active_mk_state.sum(axis=0)
    active_families_mask = bins_per_family > 0
    active_families = active_families_mask.sum()
    splits = (bins_per_family[active_families_mask] - 1).sum()
    total_packed_items = len(env.packed_boxes_info)
    total_possible_splits = max(1, total_packed_items - active_families)
    fus = 1.0 - (float(splits) / float(total_possible_splits))

    # 2. Family Utilization Ratio (FUR) - Purity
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
                max_f = max(f_counts.values())
                total_fur += (max_f / num_in_bin)
    mean_fur = total_fur / K_m

    # 3. Load Balance Deviation (LBD)
    # Normalize by distance from center to corner (matches train.py exactly)
    D_norm = np.sqrt((env.container_L / 2)**2 + (env.container_W / 2)**2 + env.container_H**2)
    g_diff = env.gk_state[active_mask].copy()
    g_diff[:, 0] -= env.container_L / 2.0
    g_diff[:, 1] -= env.container_W / 2.0
    devs = np.linalg.norm(g_diff, axis=1)
    lbd = float((devs / D_norm).sum()) / float(K_m)

    return int(K_m), float(fus), float(lbd), float(mean_fur)

def evaluate_model_batched(policy_net, instances, device, strict_family_mask=False):
    """Evaluate all benchmark instances in a GPU-batched + CPU-parallel loop (mirrors train.py)."""
    import numba
    num_envs = len(instances)

    # Support both old format (list of items) and new format (full instance dict)
    def make_env(inst):
        if isinstance(inst, dict) and 'items' in inst:
            boxes = inst['items']
            max_w = inst.get('max_weight_per_container', 1000.0)
        else:
            boxes = inst  # legacy: raw list of box dicts
            max_w = 1000.0
        env = PackingEnv(container_dims=(100, 100, 100), initial_boxes=boxes,
                         max_bins=10, max_families=5,
                         max_weight_per_container=max_w)
        # Set phi values and strict_family_mask BEFORE reset() so the initial
        # action mask is generated with the correct settings — mirrors train.py order
        env.phi_cost, env.phi_fam, env.phi_bal, env.strict_family_mask = 1.0, 5.0, 10.0, strict_family_mask
        env.curriculum_limit = len(inst['items'])
        return env

    envs = [make_env(inst) for inst in instances]

    # Match train.py: limit numba threads per instance to avoid CPU contention
    total_cores = os.cpu_count() or 4
    threads_per_instance = max(1, total_cores // num_envs)
    numba.set_num_threads(threads_per_instance)

    # 1. Initial Resets (phi and strict_family_mask already set before this call)
    obs_list = []
    info_list = []
    for env in envs:
        o, i = env.reset()
        obs_list.append(o)
        info_list.append(i)

    # Pre-allocate unpacked box states for each env (matches train.py initial population)
    unpacked_states = [np.zeros((env.max_boxes, 5), dtype=np.float32) for env in envs]
    for i, env in enumerate(envs):
        for j, b in enumerate(env.unpacked_boxes):
            unpacked_states[i][j] = [b['l'], b['w'], b['h'], b['weight'], b['family_id']]

    # Print the environment configuration once
    print(f"    [Env Config] phi_cost={envs[0].phi_cost}, phi_fam={envs[0].phi_fam}, phi_bal={envs[0].phi_bal}, strict_family_mask={envs[0].strict_family_mask}, max_weight={envs[0].max_weight_per_container}")

    dones = [False] * num_envs
    total_rewards = [0.0] * num_envs
    total_steps = [0] * num_envs
    
    # Persistent Tracking per Environment (for Retries)
    env_masks = [None] * num_envs
    last_bin_ids = [None] * num_envs
    last_pos_ids = [None] * num_envs
    retry_counts = [0] * num_envs
    
    global_step = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_envs) as executor:
        while not all(dones):
            global_step += 1
            active_idx = [i for i in range(num_envs) if not dones[i]]
            if not active_idx: break
    
            # --- PHASE A: Batch State Preparation (mirrors train.py GPU DISPATCH) ---
            with torch.no_grad():
                c_T = torch.stack([torch.tensor(obs_list[i]['container_state'], dtype=torch.float32) for i in active_idx]).to(device)
                m_T = torch.stack([torch.tensor(obs_list[i]['mk_state'], dtype=torch.float32) for i in active_idx]).to(device)
                g_T = torch.stack([torch.tensor(obs_list[i]['gk_state'], dtype=torch.float32) for i in active_idx]).to(device)
    
                # Rebuild unpacked states from live env (mirrors train.py next-step value rebuild)
                u_batch_list = []
                for i in active_idx:
                    nus = np.zeros((envs[i].max_boxes, 5), dtype=np.float32)
                    if envs[i].unpacked_boxes:
                        boxes_arr = np.array([[b['l'], b['w'], b['h'], b['weight'], b['family_id']] for b in envs[i].unpacked_boxes], dtype=np.float32)
                        nus[:len(boxes_arr)] = boxes_arr
                    u_batch_list.append(torch.tensor(nus, dtype=torch.float32))
                u_T = torch.stack(u_batch_list).to(device)
    
                # --- PHASE B: Mask Initialization (If first step for this env) ---
                # Mask is built on CPU first (6D→5D), then moved to device — mirrors train.py's DirectML-safe approach
                for i in active_idx:
                    if env_masks[i] is None:
                        m = info_list[i].get('action_mask')
                        # Pad to (max_boxes, 2, max_bins, L, W) on CPU
                        padded_m = np.zeros((envs[i].max_boxes, 2, envs[i].max_bins, envs[i].container_L, envs[i].container_W), dtype=bool)
                        padded_m[:m.shape[0]] = m
                        # Flatten Box*Orient → 100 on CPU before sending to device (DirectML cannot handle 6D)
                        env_masks[i] = padded_m.reshape(envs[i].max_boxes * 2, envs[i].max_bins, envs[i].container_L, envs[i].container_W)
    
                # --- PHASE C: Forced Action Preparation (Sturdy Logic) ---
                # Build CPU tensor first, then move to device (mirrors train.py)
                am_T_cpu = torch.stack([torch.tensor(env_masks[i], dtype=torch.bool) for i in active_idx])
                am_T = am_T_cpu.to(device)
    
                f_bins, f_pos = [], []
                any_forced = False
                for i in active_idx:
                    if retry_counts[i] > 0 and last_bin_ids[i] is not None and last_pos_ids[i] is not None:
                        f_bins.append(last_bin_ids[i])
                        f_pos.append(last_pos_ids[i])
                        any_forced = True
                    else:
                        f_bins.append(None)
                        f_pos.append(None)
    
                forced_batch = None
                if any_forced:
                    forced_batch = (f_bins, f_pos, None, None)
    
                num_active_bins = max([info_list[i].get("num_active_bins", envs[i].max_bins) for i in active_idx])
    
                action_info, _, _ = policy_net(
                    c_T, u_T, m_T, g_T,
                    action_mask=am_T, deterministic_selection=True,
                    num_active_bins=num_active_bins,
                    forced_actions=forced_batch
                )
                bin_ids, pos_ids, box_ids, orient_ids, pos_coords = action_info
    
            # Cleanup GPU tensors (mirrors train.py's STRICTER JANITOR)
            del am_T, am_T_cpu, c_T, u_T, m_T, g_T
            gc.collect()
    
            # --- PHASE D: Parallel CPU Stepping (mirrors train.py's CPU PARALLEL block) ---
            next_obs_list = [None] * num_envs
            next_info_list = [None] * num_envs
            step_results = {}
    
            def step_env(env_idx, action_dict):
                return envs[env_idx].step(action_dict)
    
            futures = []
            for b_ptr, env_idx in enumerate(active_idx):
                act = {
                    "position": pos_coords[b_ptr].cpu().tolist(),
                    "box_select": box_ids[b_ptr].item(),
                    "orientation": orient_ids[b_ptr].item()
                }
                futures.append((b_ptr, env_idx, act, executor.submit(step_env, env_idx, act)))
    
            for b_ptr, env_idx, act, future in futures:
                o, r, d, tr, info = future.result()
    
                if info.get('success', False):
                    # SUCCESS
                    obs_list[env_idx], info_list[env_idx] = o, info
                    total_rewards[env_idx] += r
                    total_steps[env_idx] += 1
                    dones[env_idx] = (d or tr)
                    # Reset retry state
                    env_masks[env_idx] = None
                    retry_counts[env_idx] = 0
                    last_bin_ids[env_idx] = None
                    last_pos_ids[env_idx] = None
                else:
                    # FAILURE (Retry/Masking Logic)
                    retry_counts[env_idx] += 1
                    last_bin_ids[env_idx] = bin_ids[b_ptr]
                    last_pos_ids[env_idx] = pos_ids[b_ptr]
    
                    # Surgical Mask
                    bx, ox = act['box_select'], act['orientation']
                    k, px, py = int(act['position'][0]), int(act['position'][1]), int(act['position'][2])
                    env_masks[env_idx][bx * 2 + ox, k, px, py] = False
    
                    # Patch Exhaustion
                    if not env_masks[env_idx][:, k, px, py].any():
                        x_s, y_s = (px // 5) * 5, (py // 5) * 5
                        env_masks[env_idx][:, k, x_s:x_s + 5, y_s:y_s + 5] = False
                        last_pos_ids[env_idx] = None  # Release lock
    
                    if retry_counts[env_idx] >= 100 or not env_masks[env_idx].any():
                        dones[env_idx] = True
    
            active_count = len([i for i in range(num_envs) if not dones[i]])
            print(f"    [Step {global_step}] Active Envs: {active_count} | Avg Reward: {np.mean(total_rewards):.2f}", end="\r")


    # Final Metrics Collection
    metrics_list = []
    for i in range(num_envs):
        k_m, fus, lbd, fur = calculate_metrics(envs[i])
        metrics_list.append({
            "total_reward": float(total_rewards[i]),
            "num_steps": int(total_steps[i]),
            "avg_reward_per_step": float(total_rewards[i] / total_steps[i]) if total_steps[i] > 0 else 0,
            "container_cost": float(k_m),
            "family_unity_score": float(fus),
            "family_utilization_ratio": float(fur),
            "load_balance_deviation": float(lbd)
        })
    print(f"\n    [Done] Validation completed in {global_step} global batch steps.")
    avg_metrics = {k: np.mean([m[k] for m in metrics_list]) for k in metrics_list[0]}
    return avg_metrics, metrics_list

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', type=str, required=True)
    parser.add_argument('--num_instances', type=int, default=10)
    parser.add_argument('--num_boxes', type=int, default=50)
    parser.add_argument('--strict_mask', action='store_true', help='Force strict family mask on')
    args = parser.parse_args()

    # --- 1. Persist Benchmark Instances ---
    instance_file = Path("benchmark_instances.json")
    if instance_file.exists():
        print(f"Loading existing benchmark instances from {instance_file}...")
        with open(instance_file, "r") as f:
            fixed_instances = json.load(f)
    else:
        print(f"Generating {args.num_instances} new benchmark instances...")
        generator = ProblemInstanceGenerator(container_size=(100, 100, 100), dim_min=10, dim_max=50)
        # Save full instance dict (not just items) to preserve max_weight_per_container
        fixed_instances = [generator.generate_instance(args.num_boxes) for _ in range(args.num_instances)]
        with open(instance_file, "w") as f:
            json.dump(fixed_instances, f)
        print(f"✓ Instances saved to {instance_file}")

    # --- 2. Setup Model ---
    policy_net = PolicyNetwork(cont_original_dim_l=100, cont_original_dim_w=100).to(DEVICE)
    policy_net.eval()

    # --- 3. Auto-Resume Logic ---
    model_dir_path = Path(args.model_dir)
    validation_dir = model_dir_path / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True) # Ensure the folder exists
    
    results_file = validation_dir / "validation_results.json"
    detailed_file = validation_dir / "validation_detailed_results.json"
    
    # Auto-detect if we should run strict family mask based on model directory name
    strict_mask_val = args.strict_mask or ("model1" in args.model_dir.lower()) or ("model5" in args.model_dir.lower())
    print(f"=== Validation Settings ===")
    print(f"Model Directory: {args.model_dir}")
    print(f"Strict Family Mask: {strict_mask_val}")
    print(f"Results File: {results_file}")
    print(f"Detailed File: {detailed_file}")
    print(f"===========================")
    validation_history = []
    detailed_history = []
    done_epochs = set()
    
    if results_file.exists():
        print(f"Found existing results at {results_file}. Resuming...")
        try:
            with open(results_file, "r") as f:
                validation_history = json.load(f)
                done_epochs = {h['epoch'] for h in validation_history}
        except Exception:
            print("Warning: Could not read existing results file. Starting fresh.")

    if detailed_file.exists():
        try:
            with open(detailed_file, "r") as f:
                detailed_history = json.load(f)
        except Exception:
            detailed_history = []

    checkpoint_files = list(Path(args.model_dir).glob("ppo_policy_epoch_*.pth"))
    checkpoint_files.sort(key=lambda x: int(re.search(r'epoch_(\d+)', x.name).group(1)))
    
    # Filter out already completed epochs
    remaining_checkpoints = [c for c in checkpoint_files if int(re.search(r'epoch_(\d+)', c.name).group(1)) not in done_epochs]

    if not remaining_checkpoints:
        print("✓ All epochs already validated!")
    else:
        print(f"Starting batched validation across {len(remaining_checkpoints)} remaining checkpoints...")
        for ckpt in remaining_checkpoints:
            epoch = int(re.search(r'epoch_(\d+)', ckpt.name).group(1))
            print(f"\n[Epoch {epoch}] Evaluating...")
            
            policy_net.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=False))
            metrics, detailed_list = evaluate_model_batched(policy_net, fixed_instances, DEVICE, strict_family_mask=strict_mask_val)
            
            metrics['epoch'] = epoch
            validation_history.append(metrics)
            
            # Store detailed list with epoch and instance info
            detailed_history.append({
                "epoch": epoch,
                "instances": [
                    {
                        "instance_id": idx,
                        **inst_metrics
                    }
                    for idx, inst_metrics in enumerate(detailed_list)
                ]
            })
            
            # --- LIVE SAVE: Save after every epoch ---
            validation_history.sort(key=lambda x: x['epoch'])
            with open(results_file, "w") as f:
                json.dump(validation_history, f, indent=2)
                
            detailed_history.sort(key=lambda x: x['epoch'])
            with open(detailed_file, "w") as f:
                json.dump(detailed_history, f, indent=2)
            
            # --- LIVE PLOT: Update graph after every epoch ---
            plot_results(validation_history, save_path=str(validation_dir / "validation_learning_curve.png"))
            
            print(f"      FUS: {metrics['family_unity_score']:.2%} | LBD: {metrics['load_balance_deviation']:.4f} | Bins: {metrics['container_cost']:.1f}")

    print("\n✓ Validation session complete.")

def plot_results(validation_history, save_path="validation_learning_curve.png"):
    """Helper to generate the learning curve plot."""
    epochs = [h['epoch'] for h in validation_history]
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Validation Learning Curve (Fixed 10 Instances)', fontsize=16, fontweight='bold')

    axs[0, 0].plot(epochs, [h['total_reward'] for h in validation_history], marker='o', color='blue')
    axs[0, 0].set_title('Avg Total Reward')
    axs[0, 1].plot(epochs, [h['container_cost'] for h in validation_history], marker='s', color='purple')
    axs[0, 1].set_title('Avg Containers Used')
    axs[1, 0].plot(epochs, [h['family_unity_score'] for h in validation_history], marker='^', color='green', label='FUS')
    axs[1, 0].plot(epochs, [h['family_utilization_ratio'] for h in validation_history], marker='v', color='teal', label='FUR')
    axs[1, 0].set_title('Family Unity (FUS & FUR)')
    axs[1, 0].legend()
    axs[1, 1].plot(epochs, [h['load_balance_deviation'] for h in validation_history], marker='x', color='red')
    axs[1, 1].set_title('Load Balance Deviation (LBD)')

    for ax in axs.flat: 
        ax.grid(True)
        ax.set_xlabel('Epoch')
        
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path, dpi=300)
    plt.close() # Close to free memory

if __name__ == "__main__":
    main()
