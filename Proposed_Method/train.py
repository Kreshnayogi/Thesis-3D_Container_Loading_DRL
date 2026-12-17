import os
import time
import random
import torch
import numpy as np
from torch import optim
import torch.nn.functional as F
from torch.distributions import Categorical
import gc
import argparse
import yaml
import logging
import json

from envs.packingEnv import PackingEnv
from envs.generator import ProblemInstanceGenerator
from models.policy import PolicyNetwork
from models.value import ValueNetwork

# --- Logging Setup ---
_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'training_log.txt')
logging.basicConfig(
    filename=_LOG_PATH,
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# --- Dual Logger to capture everything from Terminal ---
import sys
import datetime

class DualLogger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        
        # Only add timestamps to actual text, not standalone newlines/returns
        if message.strip():
            timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S - ')
            log_message = timestamp + message.replace('\r', '\n')
        else:
            log_message = message.replace('\r', '\n')
            
        self.log.write(log_message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = DualLogger(_LOG_PATH)
sys.stderr = DualLogger(_LOG_PATH)

# --- Device Detection ---
if torch.cuda.is_available():
    DEVICE_STR = 'cuda'
    torch.backends.cudnn.benchmark = True
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    _device_label = f"CUDA GPU: {torch.cuda.get_device_name(0)}"
else:
    try:
        import torch_directml
        _dml_device = torch_directml.device(0)
        DEVICE_STR = str(_dml_device)
        _device_label = f"DirectML GPU: {torch_directml.device_name(0).strip(chr(0))}"
    except ImportError:
        if torch.backends.mps.is_available():
            DEVICE_STR = 'mps'
            _device_label = "Apple MPS (M-series GPU)"
        else:
            DEVICE_STR = 'cpu'
            _device_label = f"CPU with {os.cpu_count()} threads"

print(f"Training on {_device_label}")
logging.info(f"=== Training session started | Device: {_device_label} ===")

torch.set_num_threads(os.cpu_count())
torch.set_num_interop_threads(os.cpu_count())

# --- JSON Metrics Logging ---
def save_epoch_metrics(save_path, epoch, phase, total_reward, num_steps,
                       policy_loss, value_loss, total_loss, entropy=None,
                       cc=0.0, fus=0.0, lbd=0.0, fur=0.0):
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    metrics_file = os.path.join(save_path, 'training_metrics.json')

    epoch_data = {
        'epoch': epoch,
        'phase': phase,
        'total_reward': round(float(total_reward), 4),
        'avg_reward_per_step': round(float(total_reward / num_steps) if num_steps > 0 else 0, 4),
        'num_steps': num_steps,
        'policy_loss': round(float(policy_loss), 6),
        'value_loss': round(float(value_loss), 6),
        'total_loss': round(float(total_loss), 6),
        'entropy': round(float(entropy), 4) if entropy is not None else None,
        'container_cost': round(float(cc), 2),
        'family_unity_score': round(float(fus), 4),
        'family_util_ratio': round(float(fur), 4),
        'load_balance_deviation': round(float(lbd), 4)
    }

    metrics = []
    if os.path.exists(metrics_file):
        try:
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
        except json.JSONDecodeError:
            metrics = []

    metrics.append(epoch_data)
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)

# --- Thesis Metrics Calculator ---
def calculate_thesis_metrics(env):
    active_mask = env.container_height_map.max(axis=(1, 2)) > 0
    K_m = int(active_mask.sum())
    
    if K_m == 0:
        return 0.0, 1.0, 0.0, 1.0

    active_mk_state = env.mk_state[active_mask]
    bins_per_family = active_mk_state.sum(axis=0)
    
    active_families_mask = bins_per_family > 0
    active_families = active_families_mask.sum()
    splits = (bins_per_family[active_families_mask] - 1).sum()
    
    total_packed_items = len(env.packed_boxes_info)
    total_possible_splits = max(1, total_packed_items - active_families)
    fus = 1.0 - (float(splits) / float(total_possible_splits))

    # 2. Family Utilization Ratio (FUR) - From Erbayrak et al. (2021)
    # FUR = Average per-bin purity (Max items of one family / Total items in bin)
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
    
    fur = total_fur / K_m if K_m > 0 else 0.0

    # 3. Load Balance Deviation (LBD)
    D_norm = np.sqrt((env.container_L/2)**2 + (env.container_W/2)**2 + env.container_H**2)
    
    g_diff = env.gk_state[active_mask].copy()
    g_diff[:, 0] -= env.container_L / 2.0
    g_diff[:, 1] -= env.container_W / 2.0
    
    devs = np.linalg.norm(g_diff, axis=1)
    total_deviation = (devs / D_norm).sum()
        
    lbd = float(total_deviation) / float(K_m)
    return float(K_m), float(fus), float(lbd), float(fur)

import numba

def collect_trajectories_batched(policy_net, value_net, envs, max_steps=100, device=DEVICE_STR):
    import concurrent.futures
    num_envs = len(envs)
    
    # --- HYBRID PARALLELISM SETUP ---
    total_cores = os.cpu_count() or 4
    # If we have 16 envs on 16 cores, each MUST have exactly 1 thread
    # to avoid fighting (context switching).
    threads_per_instance = max(1, total_cores // num_envs)
    numba.set_num_threads(threads_per_instance)
    
    trajectories = [[] for _ in range(num_envs)]
    
    # 1. Reset all envs and collect initial observations
    obs_list = []
    info_list = []
    for env in envs:
        o, i = env.reset()
        obs_list.append(o)
        info_list.append(i)
    
    # Pre-allocate unpacked box states for each env
    unpacked_states = [np.zeros((env.max_boxes, 5), dtype=np.float32) for env in envs]
    for i, env in enumerate(envs):
        for j, b in enumerate(env.unpacked_boxes):
            unpacked_states[i][j] = [b['l'], b['w'], b['h'], b['weight'], b['family_id']]

    dones = [False] * num_envs
    current_values = [0.0] * num_envs

    # Initial value estimate for starting states
    with torch.no_grad():
        c_batch = torch.stack([torch.tensor(o['container_state'], dtype=torch.float32) for o in obs_list]).to(device)
        u_batch = torch.stack([torch.tensor(us, dtype=torch.float32) for us in unpacked_states]).to(device)
        m_batch = torch.stack([torch.tensor(o['mk_state'], dtype=torch.float32) for o in obs_list]).to(device)
        g_batch = torch.stack([torch.tensor(o['gk_state'], dtype=torch.float32) for o in obs_list]).to(device)
        v_out = value_net(c_batch, u_batch, m_batch, g_batch)
        current_values = v_out.squeeze(-1).cpu().tolist()

    # Create a persistent ThreadPool for physics
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_envs) as executor:
        for step_num in range(max_steps):
            if all(dones): break
            
            # Identify which envs are still active
            active_idx = [i for i in range(num_envs) if not dones[i]]
            if not active_idx: break

            print(f"  [Step {step_num+1}] GPU Dispatch ({len(active_idx)} envs)...", end="\r", flush=True)
            # Initialize per-step result arrays BEFORE GPU block so all-dead guard can write to them
            next_obs_list = [None] * num_envs
            next_info_list = [None] * num_envs
            step_rewards = [0.0] * num_envs
            step_dones = [False] * num_envs

            # 2. GPU DISPATCH: Get actions for all active envs in ONE batch
            with torch.no_grad():
                c_T = torch.stack([torch.tensor(obs_list[i]['container_state'], dtype=torch.float32) for i in active_idx]).to(device)
                u_T = torch.stack([torch.tensor(unpacked_states[i], dtype=torch.float32) for i in active_idx]).to(device)
                m_T = torch.stack([torch.tensor(obs_list[i]['mk_state'], dtype=torch.float32) for i in active_idx]).to(device)
                g_T = torch.stack([torch.tensor(obs_list[i]['gk_state'], dtype=torch.float32) for i in active_idx]).to(device)
                
                # Stack masks (padded to max_boxes=50)
                mask_list = []
                for i in active_idx:
                    m = info_list[i].get('action_mask')
                    # Pad to (50, 2, max_bins, L, W)
                    padded_m = np.zeros((envs[0].max_boxes, 2, envs[0].max_bins, envs[0].container_L, envs[0].container_W), dtype=bool)
                    padded_m[:m.shape[0]] = m
                    mask_list.append(torch.tensor(padded_m, dtype=torch.bool))

                am_T_cpu = torch.stack(mask_list) # 6D tensor (B, Boxes, Orient, Bins, L, W)

                # DirectML cannot handle 6D tensors, so we must flatten Boxes and Orient on CPU first
                B_m, Box_m, Orient_m, Bin_m, L_m, W_m = am_T_cpu.shape
                am_T = am_T_cpu.view(B_m, Box_m * Orient_m, Bin_m, L_m, W_m).to(device) # 5D tensor
                
                max_active_bins = max([info_list[i].get("num_active_bins", envs[i].max_bins) for i in active_idx])

                actions, log_probs, _ = policy_net(
                    c_T, u_T, m_T, g_T,
                    action_mask=am_T, deterministic_selection=False,
                    num_active_bins=max_active_bins
                )

            # Unpack GPU results
            chosen_bins, chosen_poss, chosen_boxs, chosen_orients, chosen_pos_coords = actions
            lp_bins, lp_poss, lp_boxs, lp_orients = log_probs

            # --- STRICTER JANITOR: Step-by-Step Cleanup ---
            # Delete temporary CPU tensors used for mask dispatch
            del am_T, mask_list
            gc.collect()
            
            print(f"  [Step {step_num+1}] CPU Physics ({len(active_idx)} envs)... ", end="\r", flush=True)
            # 3. CPU PARALLEL: Step all envs in parallel threads
            def step_env(i, action_dict):
                return envs[i].step(action_dict)

            futures = []
            for batch_idx, env_idx in enumerate(active_idx):
                act = {
                    "position": chosen_pos_coords[batch_idx].cpu().tolist(),
                    "box_select": chosen_boxs[batch_idx].item(),
                    "orientation": chosen_orients[batch_idx].item()
                }
                futures.append(executor.submit(step_env, env_idx, act))

            # 4. Collect results and prepare next step
            for batch_idx, env_idx in enumerate(active_idx):
                o, r, d, tr, info = futures[batch_idx].result()
                next_obs_list[env_idx] = o
                next_info_list[env_idx] = info
                step_rewards[env_idx] = r
                step_dones[env_idx] = (d or tr)

            # 5. GPU DISPATCH: Get values for the NEXT states
            print(f"  [Step {step_num+1}] GPU Value Update...           ", end="\r", flush=True)
            next_active_idx = [i for i in active_idx if not step_dones[i]]
            next_values = [0.0] * num_envs
            
            if next_active_idx:
                with torch.no_grad():
                    # Build next unpacked states
                    next_u_batch_list = []
                    for i in next_active_idx:
                        nus = np.zeros((envs[i].max_boxes, 5), dtype=np.float32)
                        if envs[i].unpacked_boxes:
                            boxes_arr = np.array([[b['l'], b['w'], b['h'], b['weight'], b['family_id']] for b in envs[i].unpacked_boxes], dtype=np.float32)
                            nus[:len(boxes_arr)] = boxes_arr
                        next_u_batch_list.append(torch.tensor(nus, dtype=torch.float32))
                    
                    nc_T = torch.stack([torch.tensor(next_obs_list[i]['container_state'], dtype=torch.float32) for i in next_active_idx]).to(device)
                    nu_T = torch.stack(next_u_batch_list).to(device)
                    nm_T = torch.stack([torch.tensor(next_obs_list[i]['mk_state'], dtype=torch.float32) for i in next_active_idx]).to(device)
                    ng_T = torch.stack([torch.tensor(next_obs_list[i]['gk_state'], dtype=torch.float32) for i in next_active_idx]).to(device)
                    
                    v_next_out = value_net(nc_T, nu_T, nm_T, ng_T)
                    # Use .view(-1) to ensure it is always a 1D array even if batch size is 1
                    nv_list = v_next_out.view(-1).cpu().tolist()
                    for idx, env_idx in enumerate(next_active_idx):
                        next_values[env_idx] = nv_list[idx]

            # 6. Store data in trajectories
            for batch_idx, env_idx in enumerate(active_idx):
                # Prepare data for this step
                s_log_probs = (lp_bins[batch_idx].detach().cpu(), 
                               lp_poss[batch_idx].detach().cpu(), 
                               lp_boxs[batch_idx].detach().cpu(), 
                               lp_orients[batch_idx].detach().cpu())
                
                s_actions = (torch.tensor(chosen_bins[batch_idx].item()),
                             torch.tensor(chosen_poss[batch_idx].item()),
                             torch.tensor(chosen_boxs[batch_idx].item()),
                             torch.tensor(chosen_orients[batch_idx].item()))

                # Pad mask for storage (to ensure stackability in training)
                m_raw = info_list[env_idx].get('action_mask')
                padded_m_storage = np.zeros((envs[0].max_boxes, 2, envs[0].max_bins, envs[0].container_L, envs[0].container_W), dtype=bool)
                padded_m_storage[:m_raw.shape[0]] = m_raw

                # Pre-compute valid pixel mask: any box/orientation can be placed here
                # Shape: (K, L, W) - tiny compared to the full 5D mask
                valid_lw_mask = padded_m_storage.any(axis=(0, 1))  # (K, L, W)

                # MASSIVE RAM OPTIMIZATION: Pre-slice the masks here instead of saving the 5MB 5D mask.
                # Reduces memory from 5MB per step -> ~100KB per step.
                c_box = int(chosen_boxs[batch_idx].item())
                c_orient = int(chosen_orients[batch_idx].item())
                c_bin = int(chosen_bins[batch_idx].item())

                precomputed_masks = (
                    padded_m_storage[c_box, c_orient],             # am_sliced (K, L, W)
                    padded_m_storage.any(axis=(0, 1, 3, 4)),       # bin_mask (K,)
                    padded_m_storage.any(axis=(1, 2, 3, 4)),       # box_mask (Boxes,)
                    padded_m_storage[c_box, :, c_bin].any(axis=(1, 2))  # orient_mask (2,)
                )

                trajectories[env_idx].append((
                    obs_list[env_idx]['container_state'], 
                    unpacked_states[env_idx].copy(), 
                    obs_list[env_idx]['mk_state'], 
                    obs_list[env_idx]['gk_state'],
                    s_actions,
                    step_rewards[env_idx],
                    s_log_probs,
                    current_values[env_idx],
                    next_values[env_idx],
                    step_dones[env_idx],
                    precomputed_masks, # index 10: tuple of 4 tiny masks
                    None, # index 11: raw action_mask (discarded to save RAM)
                    info_list[env_idx].get('num_active_bins', envs[env_idx].max_bins),
                    valid_lw_mask  # index 13: (K, L, W) valid pixel map for encoder argmax
                ))

                # Update states for next iteration
                obs_list[env_idx] = next_obs_list[env_idx]
                info_list[env_idx] = next_info_list[env_idx]
                dones[env_idx] = step_dones[env_idx]
                current_values[env_idx] = next_values[env_idx]
                
                # Update unpacked_states[env_idx]
                nus = np.zeros((envs[env_idx].max_boxes, 5), dtype=np.float32)
                if envs[env_idx].unpacked_boxes:
                    boxes_arr = np.array([[b['l'], b['w'], b['h'], b['weight'], b['family_id']] for b in envs[env_idx].unpacked_boxes], dtype=np.float32)
                    nus[:len(boxes_arr)] = boxes_arr
                unpacked_states[env_idx] = nus


    return trajectories

def compute_returns_and_advantages(trajectory, gamma=0.99, lamb=0.96, device=DEVICE_STR):
    gae = 0
    advantages = []
    returns = []

    for step in reversed(trajectory):
        _, _, _, _, _, reward, _, value, next_value, done, _, _, _, _ = step
        delta = reward + gamma * (next_value if not done else 0) - value
        gae = delta + (gamma*lamb) * gae * (1 - int(done))
        return_t = gae + value
        returns.insert(0, return_t)
        advantages.insert(0, gae)
        
    returns = torch.tensor(returns, dtype=torch.float32).to(device)
    advantages = torch.tensor(advantages, dtype=torch.float32).to(device)
    return returns, advantages

def compute_ppo_loss(policy_net, value_net, container_states, unpacked_boxes_states, mk_states, gk_states, action_masks_sliced, old_actions_tensor, old_log_probs, advantages, returns, num_active_bins=None, epsilon=0.12, beta=0.01, device=DEVICE_STR, pre_bin_mask=None, pre_box_mask=None, pre_orient_mask=None, valid_lw_mask=None):
    # Models and data already stay on the device (GPU for DML)
    container_states_loss = container_states
    unpacked_boxes_states_loss = unpacked_boxes_states
    mk_states_loss = mk_states
    gk_states_loss = gk_states
    old_log_probs_loss = old_log_probs
    advantages_loss = advantages
    returns_loss = returns

    policy_output = policy_net(container_states_loss, unpacked_boxes_states_loss, mk_states_loss, gk_states_loss,
                               action_mask=action_masks_sliced, forced_actions=old_actions_tensor,
                               deterministic_selection=False, num_active_bins=num_active_bins,
                               pre_bin_mask=pre_bin_mask, pre_box_mask=pre_box_mask, pre_orient_mask=pre_orient_mask,
                               valid_lw_mask=valid_lw_mask)

    new_log_probs_tensor = torch.stack(policy_output[1]).sum(dim=0)
    ratio = torch.exp(new_log_probs_tensor - old_log_probs_loss)
    ratio = torch.clamp(ratio, 1e-10, 1e10)

    values = value_net(container_states_loss, unpacked_boxes_states_loss, mk_states_loss, gk_states_loss,
                       num_active_bins=num_active_bins).squeeze(-1) 

    surr1 = ratio * advantages_loss
    surr2 = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages_loss
    actor_loss = -torch.min(surr1, surr2).mean()

    # Ensure both are (BatchSize,) to avoid broadcasting warnings
    critic_loss = F.mse_loss(values.view(-1), returns_loss.view(-1))

    bin_probs_all, pos_probs_all, box_probs_all, orient_probs_all = policy_output[2]

    bin_probs_safe = torch.clamp(bin_probs_all, min=1e-9)
    pos_probs_safe = torch.clamp(pos_probs_all, min=1e-9)
    box_probs_safe = torch.clamp(box_probs_all, min=1e-9)
    ori_probs_safe = torch.clamp(orient_probs_all, min=1e-9)

    entropy_bin = -(bin_probs_all * torch.log(bin_probs_safe)).sum(dim=1).mean()
    entropy_pos = -(pos_probs_all * torch.log(pos_probs_safe)).sum(dim=1).mean()
    entropy_box = -(box_probs_all * torch.log(box_probs_safe)).sum(dim=1).mean()
    entropy_ori = -(orient_probs_all * torch.log(ori_probs_safe)).sum(dim=1).mean()

    entropy_loss = entropy_bin + entropy_pos + entropy_box + entropy_ori
    total_loss = actor_loss + critic_loss - beta * entropy_loss

    # Everything stays on the active device
    return actor_loss, critic_loss, -beta*entropy_loss, total_loss


def train_ppo(env_params, policy_net, value_net, num_epochs=400, instances_per_epoch=4, max_steps=100, ppo_epochs=10, device=DEVICE_STR, beta=0.01, save_path='saved_models', model_type=3):
    L, W, n, max_bins = env_params
    container_dims = (L, W, 100)
    policy_optimizer = optim.Adam(policy_net.parameters(), lr=3e-5)
    value_optimizer = optim.Adam(value_net.parameters(), lr=3e-4)
    
    generator = ProblemInstanceGenerator(
        container_size=(L, W, 100),
        dim_min=10, dim_max=min(50, min(L, W)),
        weight_min=10.0, weight_max=50.0,
        family_min=2, family_max=5
    )
    
    global_step = 0
    STEPS_PER_PHASE = (num_epochs * n * instances_per_epoch) // 5 
    
    policy_path = os.path.join(save_path, 'ppo_policy.pth')
    value_path = os.path.join(save_path, 'ppo_value.pth')
    if os.path.exists(policy_path) and os.path.exists(value_path):
        policy_net.load_state_dict(torch.load(policy_path, map_location=device, weights_only=False))
        value_net.load_state_dict(torch.load(value_path, map_location=device, weights_only=False))
        print("Loaded saved models. Resuming training...")
        logging.info("Loaded saved models. Resuming training...")
    
    try:
        # Calculate how many epochs each phase should last
        epochs_per_phase = max(1, num_epochs // 5)

        for epoch in range(num_epochs):
            phase = min(5, (epoch // epochs_per_phase) + 1)
            t0 = time.time()
            
            all_steps = []
            all_returns = []
            all_advantages = []
            
            epoch_cc, epoch_fus, epoch_lbd, epoch_fur, epoch_rewards = [], [], [], [], []
            
            # --- Multi-Instance Parallel Collection ---
            envs = []
            batch_family_counts = []
            batch_item_counts = []
            
            # Apply State-Complexity Scaling (Curriculum Models 4 and 5)
            if model_type in [4, 5]:
                # Both model 4 and 5 use the same item/family growth curriculum
                current_n = 10 * phase
                generator.family_max = min(5, phase + 1)
                generator.family_min = 2
            else:
                current_n = n
                generator.family_max = 5
                generator.family_min = 2

            for i in range(instances_per_epoch):
                instance = generator.generate_instance(current_n)
                batch_family_counts.append(instance['num_families'])
                batch_item_counts.append(len(instance['items']))
                env = PackingEnv(container_dims=container_dims, initial_boxes=instance['items'], max_bins=max_bins, max_families=5, render_mode=None, max_weight_per_container=instance['max_weight_per_container'])

                env.curriculum_limit = 50
                
                # Apply phase curriculum based on model_type
                if model_type == 1:
                    # Type 1: No Curriculum, Strict Mask
                    env.phi_cost, env.phi_fam, env.phi_bal, env.strict_family_mask = 1.0, 5.0, 10.0, True
                elif model_type == 2:
                    # Type 2: No Curriculum, No Strict Mask
                    env.phi_cost, env.phi_fam, env.phi_bal, env.strict_family_mask = 1.0, 5.0, 10.0, False
                elif model_type == 3:
                    # Type 3: Full Curriculum (Phase-based)
                    if phase == 1: env.phi_cost, env.phi_fam, env.phi_bal, env.strict_family_mask = 1.0, 0.0, 0.0, False
                    elif phase == 2: env.phi_cost, env.phi_fam, env.phi_bal, env.strict_family_mask = 1.0, 0.0, 5.0, False
                    elif phase == 3: env.phi_cost, env.phi_fam, env.phi_bal, env.strict_family_mask = 1.0, 2.5, 5.0, True
                    elif phase == 4: env.phi_cost, env.phi_fam, env.phi_bal, env.strict_family_mask = 1.0, 2.5, 5.0, False
                    else: env.phi_cost, env.phi_fam, env.phi_bal, env.strict_family_mask = 1.0, 5.0, 10.0, False
                elif model_type == 4:
                    # Type 4: Item/Family Scaling, no strict family mask
                    env.phi_cost, env.phi_fam, env.phi_bal, env.strict_family_mask = 1.0, 5.0, 10.0, False
                elif model_type == 5:
                    # Type 5: Same as Model 4 but with strict family mask
                    env.phi_cost, env.phi_fam, env.phi_bal, env.strict_family_mask = 1.0, 5.0, 10.0, True
                
                envs.append(env)

            print(f"  -> Families in batch: {', '.join(map(str, batch_family_counts))}")
            print(f"  -> Items in batch: {', '.join(map(str, batch_item_counts))}")
            print(f"  -> Penalty Weights Model Type {model_type}: phi_cost={env.phi_cost}, phi_fam={env.phi_fam}, phi_bal={env.phi_bal}, phi_drop={env.phi_drop}, strict_family_mask={env.strict_family_mask}")
            print(f"  -> Collecting {instances_per_epoch} instances in parallel batch...", end="\r", flush=True)
            batch_trajectories = collect_trajectories_batched(policy_net, value_net, envs, max_steps, device)
            print(f"  -> Finished Parallel Collection | Instances: {instances_per_epoch}")

            for i, trajectory in enumerate(batch_trajectories):
                # Calculate metrics for logging
                cc, fus, lbd, fur = calculate_thesis_metrics(envs[i])
                reward_sum = sum([t[5] for t in trajectory])
                
                epoch_cc.append(cc)
                epoch_fus.append(fus)
                epoch_lbd.append(lbd)
                epoch_fur.append(fur)
                epoch_rewards.append(reward_sum)
                
                # Compute returns per individual trajectory
                ret, adv = compute_returns_and_advantages(trajectory, device=device)
                all_steps.extend(trajectory)
                all_returns.append(ret)
                all_advantages.append(adv)
                global_step += len(trajectory)

            # --- Merge Data for PPO Update ---
            returns = torch.cat(all_returns)
            advantages = torch.cat(all_advantages)
            
            gc.collect()
            if 'cuda' in device: torch.cuda.empty_cache()
            
            c_states_all   = torch.stack([torch.tensor(s[0], dtype=torch.float32) for s in all_steps])
            ubs_states_all = torch.stack([torch.tensor(s[1], dtype=torch.float32) for s in all_steps])
            mk_states_all  = torch.stack([torch.tensor(s[2], dtype=torch.float32) for s in all_steps])
            gk_states_all  = torch.stack([torch.tensor(s[3], dtype=torch.float32) for s in all_steps])
            
            bin_idxs_cpu    = torch.stack([s[4][0] for s in all_steps])
            pos_idxs_cpu    = torch.stack([s[4][1] for s in all_steps])
            box_idxs_cpu    = torch.stack([s[4][2] for s in all_steps])
            orient_idxs_cpu = torch.stack([s[4][3] for s in all_steps])

            am_sample = all_steps[0][10]
            if am_sample is not None:
                am_sliced_list = []
                bin_masks_list = []
                box_masks_list = []
                orient_masks_list = []
                valid_lw_masks_list = []
                
                for idx, s in enumerate(all_steps):
                    pm = s[10]  # Tuple of 4 precomputed masks
                    
                    am_sliced_list.append(torch.tensor(pm[0], dtype=torch.bool))
                    bin_masks_list.append(torch.tensor(pm[1], dtype=torch.bool))
                    box_masks_list.append(torch.tensor(pm[2], dtype=torch.bool))
                    orient_masks_list.append(torch.tensor(pm[3], dtype=torch.bool))
                    valid_lw_masks_list.append(torch.tensor(s[13], dtype=torch.bool))
                
                am_all_gpu = torch.stack(am_sliced_list)
                bm_all_gpu = torch.stack(bin_masks_list)
                sm_all_gpu = torch.stack(box_masks_list)
                om_all_gpu = torch.stack(orient_masks_list)
                vlw_all_gpu = torch.stack(valid_lw_masks_list)
            else:
                am_all_gpu = None
                bm_all_gpu = None
                sm_all_gpu = None
                om_all_gpu = None
                vlw_all_gpu = None

            bin_idxs_all    = bin_idxs_cpu
            pos_idxs_all    = pos_idxs_cpu
            box_idxs_all    = box_idxs_cpu
            orient_idxs_all = orient_idxs_cpu

            old_log_probs_all = torch.stack([torch.stack(list(s[6])).sum() for s in all_steps])
            active_bins_all = torch.tensor([s[12] for s in all_steps])

            if len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)
            
            # Use a smaller batch size to avoid OOM on DirectML/AMD GPU
            batch_size = 32
            num_samples = len(all_steps)
            
            total_actor_loss = 0
            total_critic_loss = 0
            total_entropy = 0
            total_loss_val = 0
            
            for _ in range(ppo_epochs):
                indices = torch.randperm(num_samples)
                
                for start in range(0, num_samples, batch_size):
                    end = start + batch_size
                    mb_idx = indices[start:end]
                    
                    mb_container = c_states_all[mb_idx].contiguous().to(device)
                    mb_unpacked  = ubs_states_all[mb_idx].contiguous().to(device)
                    mb_mk        = mk_states_all[mb_idx].contiguous().to(device)
                    mb_gk        = gk_states_all[mb_idx].contiguous().to(device)
                    mb_mask      = am_all_gpu[mb_idx].contiguous().to(device) if am_all_gpu is not None else None
                    mb_actions   = (bin_idxs_all[mb_idx].contiguous().to(device), 
                                      pos_idxs_all[mb_idx].contiguous().to(device), 
                                      box_idxs_all[mb_idx].contiguous().to(device), 
                                      orient_idxs_all[mb_idx].contiguous().to(device))
                                      
                    mb_old_log_probs = old_log_probs_all[mb_idx].contiguous().to(device)
                    mb_advantages    = advantages[mb_idx].contiguous().to(device)
                    mb_returns       = returns[mb_idx].contiguous().to(device)
                    mb_active_bins   = active_bins_all[mb_idx].contiguous().to(device)
                    
                    mb_bm = bm_all_gpu[mb_idx].to(device) if bm_all_gpu is not None else None
                    mb_sm = sm_all_gpu[mb_idx].to(device) if sm_all_gpu is not None else None
                    mb_om = om_all_gpu[mb_idx].to(device) if om_all_gpu is not None else None
                    mb_vlw = vlw_all_gpu[mb_idx].to(device) if vlw_all_gpu is not None else None

                    actor_loss, critic_los, beta_entropy, loss = compute_ppo_loss(
                        policy_net, value_net, 
                        mb_container, mb_unpacked, mb_mk, mb_gk, 
                        mb_mask, mb_actions, mb_old_log_probs, 
                        mb_advantages, mb_returns, 
                        num_active_bins=mb_active_bins,
                        beta=beta, device=device,
                        pre_bin_mask=mb_bm, pre_box_mask=mb_sm, pre_orient_mask=mb_om,
                        valid_lw_mask=mb_vlw
                    )
                    
                    total_actor_loss += actor_loss.item()
                    total_critic_loss += critic_los.item()
                    total_entropy += beta_entropy.item()
                    total_loss_val += loss.item()
                    
                    policy_optimizer.zero_grad()
                    value_optimizer.zero_grad()
                    loss.backward()
                    
                    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=0.5)
                    torch.nn.utils.clip_grad_norm_(value_net.parameters(), max_norm=0.5)
                    
                    policy_optimizer.step()
                    value_optimizer.step()

            # --- STRICTER JANITOR: Post-Update Cleanup ---
            # Delete giant tensors used for the PPO update
            del c_states_all, ubs_states_all, mk_states_all, gk_states_all
            if am_all_gpu is not None: del am_all_gpu
            if bm_all_gpu is not None: del bm_all_gpu
            if sm_all_gpu is not None: del sm_all_gpu
            if om_all_gpu is not None: del om_all_gpu
            del returns, advantages, all_steps, all_returns, all_advantages
            del batch_trajectories, envs
            
            # Final trash collection for this epoch
            gc.collect()

            if (epoch + 1) % 10 == 0:
                if not os.path.exists(save_path):
                    os.makedirs(save_path)
                # Save unique epoch files (your original logic)
                torch.save(policy_net.state_dict(), os.path.join(save_path, f'ppo_policy_epoch_{epoch+1}.pth'))
                torch.save(value_net.state_dict(), os.path.join(save_path, f'ppo_value_epoch_{epoch+1}.pth'))
                # Save the "latest" files
                torch.save(policy_net.state_dict(), os.path.join(save_path, 'ppo_policy.pth'))
                torch.save(value_net.state_dict(), os.path.join(save_path, 'ppo_value.pth'))
                
                # --- NEW: SAVE THE EPOCH NUMBER ---
                checkpoint_data = {
                    'last_epoch': epoch,
                    'global_step': global_step
                }
                with open(os.path.join(save_path, 'checkpoint.json'), 'w') as f:
                    json.dump(checkpoint_data, f)

            # --- Terminal Output Formatting ---
            num_updates = ppo_epochs * ((num_samples + batch_size - 1) // batch_size)
            mean_reward = np.mean(epoch_rewards)
            mean_cc = np.mean(epoch_cc)
            mean_fus = np.mean(epoch_fus) * 100  
            mean_fur = np.mean(epoch_fur) * 100  
            mean_lbd = np.mean(epoch_lbd) * 100  
            
            elapsed_time = time.time() - t0
            mins, secs = divmod(int(elapsed_time), 60)

            log_msg = (f"\nEpoch [{epoch + 1}/{num_epochs}] (Phase {phase})\n"
                       f"-------------------------------\n"
                       f"Mean Reward:       {mean_reward:.2f}\n"
                       f"Mean Cont. Cost:   {mean_cc:.2f} Bins\n"
                       f"Mean Family Unity: {mean_fus:.1f}% (FUS)\n"
                       f"Mean Family Util:  {mean_fur:.1f}% (FUR)\n"
                       f"Mean Load Dev.:    {mean_lbd:.1f}% (LBD)\n"
                       f"Time per Epoch:    {mins}m {secs}s\n"
                       f"Actor/Critic Loss: {total_actor_loss/num_updates:.4f} / {total_critic_loss/num_updates:.4f}\n"
                       f"-------------------------------")
            print(log_msg)
            logging.info(log_msg)

            save_epoch_metrics(
                save_path=save_path,
                epoch=epoch + 1,
                phase=phase,
                total_reward=mean_reward,
                num_steps=num_samples,
                policy_loss=total_actor_loss / num_updates,
                value_loss=total_critic_loss / num_updates,
                total_loss=total_loss_val / num_updates,
                entropy=total_entropy / num_updates,
                cc=mean_cc, fus=np.mean(epoch_fus), lbd=np.mean(epoch_lbd), fur=np.mean(epoch_fur)
            )
            
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving model...")
        logging.info("Training interrupted by user. Saving model...")
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        torch.save(policy_net.state_dict(), os.path.join(save_path, 'ppo_policy.pth'))
        torch.save(value_net.state_dict(), os.path.join(save_path, 'ppo_value.pth'))
        print(f"Models saved to {save_path}/. Exiting safely.")
        return
    except Exception as e:
        logging.exception(f"Training crashed with unhandled exception: {e}")
        raise
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PPO training on packing environment.")
    parser.add_argument('--config', type=str, help='Path to YAML config file')
    parser.add_argument('--length', type=int, default=100, help='Length of the container')
    parser.add_argument('--width', type=int, default=100, help='Width of the container')
    parser.add_argument('--max_bins', type=int, default=10, help='Maximum simultaneous bins')
    parser.add_argument('--num_boxes', type=int, default=50, help='Number of boxes to sample')
    parser.add_argument('--epochs', type=int, default=100, help='Number of PPO training epochs')
    parser.add_argument('--instances_per_epoch', type=int, default=16, help='Number of instances generated per epoch')
    parser.add_argument('--ppo_epochs', type=int, default=10, help='Number of PPO sub-epochs')
    parser.add_argument('--beta', type=float, default=0.03, help='Entropy regularization term')
    parser.add_argument('--save_path', type=str, default='saved_models', help='Path to save the trained model')
    parser.add_argument('--model_type', type=int, default=3, choices=[1, 2, 3, 4, 5], 
                        help='Training Type: 1 (No Curriculum + Strict Mask), 2 (No Curriculum), 3 (Phase Curriculum), 4 (Item/Family Scaling), 5 (Item/Family Scaling + Strict Family Mask)')

    args = parser.parse_args()

    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        for key, value in config.items():
            setattr(args, key, value)

    # Dynamic save path based on model type
    if args.save_path == 'saved_models':
        args.save_path = f"saved_models_model{args.model_type}"

    L = args.length
    W = args.width
    num_boxes = args.num_boxes
    max_bins = args.max_bins
    env_params = (L, W, num_boxes, max_bins)

    device = DEVICE_STR 

    policy_net = PolicyNetwork(cont_original_dim_l=L, cont_original_dim_w=W).to(device)
    value_net = ValueNetwork(cont_original_dim_l=L, cont_original_dim_w=W).to(device)

    train_ppo(env_params, policy_net, value_net,
              num_epochs=args.epochs,
              instances_per_epoch=args.instances_per_epoch,
              max_steps=100,
              ppo_epochs=args.ppo_epochs,
              beta=args.beta,
              device=device,
              save_path=args.save_path,
              model_type=args.model_type)
    
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    torch.save(policy_net.state_dict(), os.path.join(args.save_path, 'ppo_policy.pth'))
    torch.save(value_net.state_dict(), os.path.join(args.save_path, 'ppo_value.pth'))