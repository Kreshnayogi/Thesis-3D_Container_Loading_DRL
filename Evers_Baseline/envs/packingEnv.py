import gymnasium as gym
from gymnasium import spaces
import numpy as np
from numba import njit, prange
import copy
import math
import logging

@njit(parallel=True, fastmath=True, cache=True, nogil=True)
def numba_max_min_pool2d(hmap, kernel_l, kernel_w):
    K, L, W = hmap.shape
    out_L = L - kernel_l + 1
    out_W = W - kernel_w + 1
    
    out_max = np.empty((K, out_L, out_W), dtype=hmap.dtype)
    out_min = np.empty((K, out_L, out_W), dtype=hmap.dtype)
    
    for k in prange(K):
        for i in range(out_L):
            for j in range(out_W):
                w_max = hmap[k, i, j]
                w_min = hmap[k, i, j]
                for x in range(kernel_l):
                    for y in range(kernel_w):
                        val = hmap[k, i+x, j+y]
                        if val > w_max: w_max = val
                        if val < w_min: w_min = val
                out_max[k, i, j] = w_max
                out_min[k, i, j] = w_min
                
    return out_max, out_min

@njit(parallel=True, fastmath=True, cache=True, nogil=True)
def numba_batch_check_stability(hmap_numpy, mask, b_idx, o_idx, bins_to_check, potential_bins, potential_x, potential_y, int_l, int_w):
    for idx in prange(len(potential_x)):
        i_in_check = potential_bins[idx]
        px = potential_x[idx]
        py = potential_y[idx]
        bin_idx = bins_to_check[i_in_check]
        
        # Assume unstable until proven otherwise
        mask[b_idx, o_idx, bin_idx, px, py] = False
        
        footprint = hmap_numpy[i_in_check, px : px+int_l, py : py+int_w]
        
        base_z = np.max(footprint)
        count = 0
        min_x = int_l
        max_x = -1
        min_y = int_w
        max_y = -1
        
        for i in range(int_l):
            for j in range(int_w):
                if footprint[i, j] == base_z:
                    count += 1
                    if i < min_x: min_x = i
                    if i > max_x: max_x = i
                    if j < min_y: min_y = j
                    if j > max_y: max_y = j
            
        if count == int_l * int_w:
            # 100% full support (flat). Geometrically stable by definition.
            # FAST PATH: Skip expensive angle sorting and trig calculations!
            mask[b_idx, o_idx, bin_idx, px, py] = True
            continue
            
        span_x = max_x - min_x + 1
        span_y = max_y - min_y + 1
        if span_x < (int_l * 0.5) or span_y < (int_w * 0.5):
            # Support Spread Constraint
            continue
            
        x_idx = np.empty(count, dtype=np.float64)
        y_idx = np.empty(count, dtype=np.float64)
        
        c = 0
        for i in range(int_l):
            for j in range(int_w):
                if footprint[i, j] == base_z:
                    is_bound = False
                    if i == 0 or i == int_l - 1 or j == 0 or j == int_w - 1:
                        is_bound = True
                    elif footprint[i-1, j] != base_z or footprint[i+1, j] != base_z or \
                         footprint[i, j-1] != base_z or footprint[i, j+1] != base_z:
                        is_bound = True
                    
                    if is_bound:
                        x_idx[c] = i
                        y_idx[c] = j
                        c += 1
            
        cx = int_l / 2.0
        cy = int_w / 2.0
        
        angles = np.empty(c, dtype=np.float64)
        valid_count = 0
        
        for i in range(c):
            dx = (x_idx[i] + 0.5) - cx
            dy = (y_idx[i] + 0.5) - cy
            
            if dx != 0.0 or dy != 0.0:
                angles[valid_count] = math.atan2(dy, dx)
                valid_count += 1
                
        if valid_count == 0:
            continue
            
        valid_angles = angles[:valid_count]
        valid_angles.sort()
        
        max_gap = 0.0
        for i in range(valid_count - 1):
            gap = valid_angles[i+1] - valid_angles[i]
            if gap > max_gap:
                max_gap = gap
                
        wrap_gap = 2 * math.pi - (valid_angles[valid_count-1] - valid_angles[0])
        if wrap_gap > max_gap:
            max_gap = wrap_gap
            
        # Evers and Schyns (2024): Non-collinear support strictly required.
        if max_gap < (math.pi - 0.1):
            mask[b_idx, o_idx, bin_idx, px, py] = True

@njit(parallel=True, fastmath=True, cache=True, nogil=True)
def numba_update_plane_features(h, f_out):
    L, W = h.shape
    
    for r in prange(L):
        for c in range(W):
            val = h[r, c]
            f_out[r, c, 0] = val
            
            # Feature 1: RIGHT (e_w)
            e_w = W - c
            for k in range(c + 1, W):
                if h[r, k] != val:
                    e_w = k - c
                    break
            f_out[r, c, 1] = e_w
            
            # Feature 5: RIGHT_NEXT (f_w)
            f_w = W - c
            for k in range(c + 1, W):
                if h[r, k] > val:
                    f_w = k - c
                    break
            f_out[r, c, 5] = f_w
            
            # Feature 3: LEFT (e_-w)
            e_min_w = c
            for k in range(c - 1, -1, -1):
                if h[r, k] != val:
                    e_min_w = c - k - 1
                    break
            f_out[r, c, 3] = e_min_w
            
            # Feature 2: DOWN (e_l)
            e_l = L - r
            for k in range(r + 1, L):
                if h[k, c] != val:
                    e_l = k - r
                    break
            f_out[r, c, 2] = e_l
            
            # Feature 6: DOWN_NEXT (f_l)
            f_l = L - r
            for k in range(r + 1, L):
                if h[k, c] > val:
                    f_l = k - r
                    break
            f_out[r, c, 6] = f_l
            
            # Feature 4: UP (e_-l)
            e_min_l = r
            for k in range(r - 1, -1, -1):
                if h[k, c] != val:
                    e_min_l = r - k - 1
                    break
            f_out[r, c, 4] = e_min_l


class PackingEnv(gym.Env):
    metadata = {'render_modes': ['human', 'ansi', 'rgb_array'], 'render_fps': 4}

    def __init__(self, container_dims=(100, 100, 100), initial_boxes=[], max_boxes=50, max_bins=5, max_families=5, render_mode=None, max_weight_per_container=None):
        super().__init__()

        # Handle both (L, W) legacy and (L, W, H) new formats gracefully
        if len(container_dims) == 3:
            self.container_L, self.container_W, self.container_H = container_dims
        else:
            self.container_L, self.container_W = container_dims
            self.container_H = 100.0
        self.max_bins = max_bins
        self.max_families = max_families
        self.initial_boxes_dicts = copy.deepcopy(initial_boxes)
        self.max_boxes = max(max_boxes, len(initial_boxes))

        self.max_weight_per_container = max_weight_per_container if max_weight_per_container is not None else 1000.0

        self.render_mode = render_mode

        # Evers Baseline: Neutralize all family and balance parameters
        self.phi_cost = 0.0
        self.phi_fam = 0.0
        self.phi_bal = 0.0
        self.phi_drop = 10.0  # Terminal unpacked penalty coefficient 
        self.strict_family_mask = False

        # --- Action Space ---
        self.action_space = spaces.Dict({
            "position": spaces.MultiDiscrete([self.max_bins, self.container_L, self.container_W]),
            "box_select": spaces.Discrete(self.max_boxes),
            "orientation": spaces.Discrete(2) # 0: (l,w,h), 1: (w,l,h)
        })

        # --- Observation Space ---
        max_dim_obs = max(self.container_L, self.container_W, 100.0) # Ensure float for Box space high
        self.observation_space = spaces.Dict({
            "unpacked_boxes_state": spaces.Box(
                low=0, high=max_dim_obs,
                shape=(self.max_boxes, 5), dtype=np.float32 # l, w, h, weight, family_id
            ),
            "container_state": spaces.Box(
                low=-max_dim_obs,
                high=max_dim_obs,
                shape=(self.max_bins, self.container_L, self.container_W, 7), dtype=np.float32
            ),
            "mk_state": spaces.Box(
                low=0, high=1, shape=(self.max_bins, self.max_families), dtype=np.float32
            ),
            "gk_state": spaces.Box(
                low=0, high=max_dim_obs, shape=(self.max_bins, 3), dtype=np.float32
            )
        })

        # Internal state
        self.unpacked_boxes = []
        self.packed_boxes_info = []
        self.container_height_map = np.zeros((self.max_bins, self.container_L, self.container_W), dtype=np.float32)
        self.container_state_cache = np.zeros((self.max_bins, self.container_L, self.container_W, 7), dtype=np.float32)
        self.container_weight = np.zeros(self.max_bins, dtype=np.float32)  # Track weight per bin
        self.mk_state = np.zeros((self.max_bins, self.max_families), dtype=np.float32)
        self.gk_state = np.zeros((self.max_bins, 3), dtype=np.float32)
        self.bin_ever_opened = np.zeros(self.max_bins, dtype=bool)  # Track if bin was opened before

        self.steps_taken = 0
        self.max_episode_steps = len(initial_boxes) * 3

        # --- INCREMENTAL MASK CACHE (RAM Optimization) ---
        # Cache shape: (max_boxes, orientations, max_bins, L, W)
        self.action_mask_cache = np.zeros((self.max_boxes, 2, self.max_bins, self.container_L, self.container_W), dtype=bool)
        self.bin_mask_dirty = np.ones(self.max_bins, dtype=bool) # Track which bins need re-calculation


    def _get_oriented_dimensions(self, box_dims, orientation_idx):
        l, w, h = box_dims
        if orientation_idx == 0: return (l, w, h) # (l, w, h)
        if orientation_idx == 1: return (w, l, h) # (w, l, h) - Rotated on Z-axis
        raise ValueError(f"Invalid orientation index: {orientation_idx}")


    def _update_plane_features_for_bin(self, b_idx):
        """
        Calculates the 7-channel Que-style plane features using memory-efficient Numba vectorization.
        Channels: [h, e_l, e_w, e_-l, e_-w, f_l, f_w]
        """
        h = self.container_height_map[b_idx]
        f_out = self.container_state_cache[b_idx]
        numba_update_plane_features(h, f_out)

    def _get_obs(self):
        unpacked_state = np.zeros((self.max_boxes, 5), dtype=np.float32)
        if self.unpacked_boxes:
            boxes_arr = np.array([[b['l'], b['w'], b['h'], b['weight'], b['family_id']] for b in self.unpacked_boxes], dtype=np.float32)
            unpacked_state[:len(boxes_arr)] = boxes_arr

        return {
            "unpacked_boxes_state": unpacked_state,
            "container_state": self.container_state_cache.copy(),
            "mk_state": self.mk_state.copy(),
            "gk_state": self.gk_state.copy()
        }

    def _get_info(self):
        max_h = np.max(self.container_height_map) if self.container_height_map.any() else 0.0
        # Determine num_active_bins: last opened + 1
        bin_has_boxes = (self.container_height_map.max(axis=1).max(axis=1) > 0)
        last_opened_idx = -1
        if bin_has_boxes.any():
            last_opened_idx = np.where(bin_has_boxes)[0].max()
        num_active_bins = min(last_opened_idx + 2, self.max_bins)
        
        return {
            "max_packed_height": float(max_h),
            "num_packed_boxes": len(self.packed_boxes_info),
            "num_unpacked_boxes": len(self.unpacked_boxes),
            "total_packed_volume": sum(b['oriented_dims'][0] * b['oriented_dims'][1] * b['oriented_dims'][2] for b in self.packed_boxes_info),
            "steps_taken": self.steps_taken,
            "num_active_bins": int(num_active_bins),
            "action_mask": self._generate_action_mask()
        }
    
    def _generate_action_mask(self):
        if len(self.unpacked_boxes) == 0:
            return np.zeros((self.max_boxes, 2, self.max_bins, self.container_L, self.container_W), dtype=bool)

        # Recalculate mask for CURRENT boxes (Stateless to avoid index-shift bugs)
        num_curr = len(self.unpacked_boxes)
        mask = np.zeros((num_curr, 2, self.max_bins, self.container_L, self.container_W), dtype=bool)
        
        # Determine active bins + first empty bin to save computation
        bin_has_boxes = self.container_height_map.max(axis=(1, 2)) > 0
        active_bins = np.where(bin_has_boxes)[0].tolist()
        potential_indices = active_bins.copy()
        if len(active_bins) < self.max_bins:
            empty_bins = np.where(~bin_has_boxes)[0]
            if len(empty_bins) > 0:
                potential_indices.append(int(empty_bins[0]))
        
        # DELTA UPDATE: Only recalculate bins that actually changed (dirty)
        bins_to_update = [b for b in potential_indices if self.bin_mask_dirty[b]]
        
        if len(bins_to_update) > 0:
            hmap_dirty = self.container_height_map[bins_to_update]
            pooling_cache = {}
            geometry_cache = {}
            bins_arr = np.array(bins_to_update, dtype=np.int64)

            for b_idx, box_dict in enumerate(self.unpacked_boxes):
                box_id = box_dict.get("_internal_id", b_idx)
                box_dims = (box_dict["l"], box_dict["w"], box_dict["h"])
                box_weight = box_dict["weight"]
                weight_ok_bins = (self.container_weight + box_weight) <= self.max_weight_per_container
                
                for o_idx in range(2):
                    l, w, h = self._get_oriented_dimensions(box_dims, o_idx)
                    int_l, int_w = int(l), int(w)
                    if int_l > self.container_L or int_w > self.container_W:
                        self.action_mask_cache[box_id, o_idx, bins_to_update] = False
                        continue

                    Lv, Wv = self.container_L - int_l + 1, self.container_W - int_w + 1
                    geom_key = (int_l, int_w, h)
                    
                    if geom_key in geometry_cache:
                        combined_ok = geometry_cache[geom_key]
                    else:
                        dim_key = (int_l, int_w)
                        if dim_key in pooling_cache:
                            win_max, win_min = pooling_cache[dim_key]
                        else:
                            win_max, win_min = numba_max_min_pool2d(hmap_dirty, int_l, int_w)
                            pooling_cache[dim_key] = (win_max, win_min)

                        height_ok = (win_max + h) <= self.container_H
                        flat = (win_min == win_max)
                        
                        cx, cy = int_l // 2, int_w // 2
                        center_h = hmap_dirty[:, cx : cx + Lv, cy : cy + Wv]
                        center_supported = (center_h == win_max)
                        
                        combined_ok = height_ok & (flat | center_supported)
                        geometry_cache[geom_key] = combined_ok.copy()

                    # Phase 1: Write proxy directly to global cache for the dirty bins
                    self.action_mask_cache[box_id, o_idx, bins_to_update] = False
                    self.action_mask_cache[box_id, o_idx, bins_to_update, :Lv, :Wv] = combined_ok & weight_ok_bins[bins_to_update, np.newaxis, np.newaxis]

                    # Phase 2: Exact angular gap stability check
                    sub_mask = self.action_mask_cache[box_id, o_idx][bins_to_update]
                    i_arr, px_arr, py_arr = np.where(sub_mask)
                    if len(px_arr) > 0:
                        numba_batch_check_stability(
                            hmap_dirty, self.action_mask_cache,
                            box_id, o_idx,
                            bins_arr,
                            i_arr.astype(np.int64),
                            px_arr.astype(np.int64),
                            py_arr.astype(np.int64),
                            int_l, int_w
                        )

            # Mark all updated bins as clean
            for b in bins_to_update:
                self.bin_mask_dirty[b] = False

        # Assemble the final step mask directly from the incremental cache
        for b_idx, box_dict in enumerate(self.unpacked_boxes):
            box_id = box_dict.get("_internal_id", b_idx)
            mask[b_idx, :, potential_indices] = self.action_mask_cache[box_id, :, potential_indices]

        if self.strict_family_mask and len(self.unpacked_boxes) > 0:
            num_unpacked = len(self.unpacked_boxes)
            box_families = np.array([b["family_id"] for b in self.unpacked_boxes], dtype=int)
            family_presence_NK = self.mk_state[:, box_families].T == 1.0 
            
            # Re-calculate 'can_fit_in_bin' for the current state
            # mask is (N, 2, K, L, W). We want (N, K)
            can_fit_in_bin_NK = mask.any(axis=(1, 3, 4)) # Reduces Orientations, L, and W
            can_fit_in_fam_bin = (can_fit_in_bin_NK & family_presence_NK).any(axis=1)
            invalid_bins_NK = can_fit_in_fam_bin[:, None] & ~family_presence_NK
            
            if invalid_bins_NK.any():
                mask &= ~invalid_bins_NK[:, np.newaxis, :, np.newaxis, np.newaxis]

        return mask

    def _update_mk_gk_for_bin(self, bin_idx):
        boxes_in_bin = [b for b in self.packed_boxes_info if b['bin'] == bin_idx]
        self.mk_state[bin_idx].fill(0)
        self.gk_state[bin_idx].fill(0)
        
        if not boxes_in_bin:
            return
            
        fam_ids = np.array([b['dict']['family_id'] for b in boxes_in_bin], dtype=int)
        valid_fams = fam_ids[fam_ids < self.max_families]
        self.mk_state[bin_idx, valid_fams] = 1.0
        
        weights = np.array([b['dict']['weight'] for b in boxes_in_bin], dtype=np.float32)
        total_weight = weights.sum()
        
        if total_weight > 0:
            dims = np.array([b['oriented_dims'] for b in boxes_in_bin], dtype=np.float32)
            pos = np.array([b['pos'] for b in boxes_in_bin], dtype=np.float32)
            centers = pos + dims / 2.0
            weighted_centers = weights[:, None] * centers
            self.gk_state[bin_idx] = weighted_centers.sum(axis=0) / total_weight

    # -------------------------------------------------------------
    # MULTI-OBJECTIVE EVALUATORS (Erbayrak et al.)
    # -------------------------------------------------------------
    def _calculate_global_fragmentation(self):
        """Calculates Omega (Total unique bins used by each family minus 1, to only penalize splits)"""
        bins_used_per_family = np.sum(self.mk_state, axis=0)
        splits = np.sum(np.maximum(0, bins_used_per_family - 1))
        return float(splits)
        
    def _calculate_global_imbalance(self):
        """Calculates Psi (Normalized Euclidean distance of CoG to Center)"""
        active_mask = self.container_height_map.max(axis=(1, 2)) > 0
        if not active_mask.any(): return 0.0
            
        D_norm = math.sqrt((self.container_L/2)**2 + (self.container_W/2)**2 + self.container_H**2)
        
        g_diff = self.gk_state[active_mask].copy()
        g_diff[:, 0] -= self.container_L / 2.0
        g_diff[:, 1] -= self.container_W / 2.0
        
        devs = np.linalg.norm(g_diff, axis=1)
        total_dev = (devs / D_norm).sum()
            
        return float(total_dev)


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # --- CURRICULUM LOGIC ---
        limit = getattr(self, 'curriculum_limit', len(self.initial_boxes_dicts))
        self.unpacked_boxes = copy.deepcopy(self.initial_boxes_dicts[:limit])
        for i, b in enumerate(self.unpacked_boxes):
            b["_internal_id"] = i

        self.packed_boxes_info = []
        self.container_height_map.fill(0)
        self.container_state_cache.fill(0)
        self.container_weight.fill(0)
        self.bin_ever_opened.fill(False)
        for b in range(self.max_bins):
            self._update_plane_features_for_bin(b)

        self.mk_state.fill(0)
        self.gk_state.fill(0)

        self.steps_taken = 0
        self.prev_omega_t = 0.0
        self.prev_psi_t = 0.0

        # Reset incremental mask cache
        self.action_mask_cache.fill(False)
        self.bin_mask_dirty.fill(True)

        return self._get_obs(), self._get_info()

    def _is_valid_placement(self, box_dims, position):
        box_l, box_w, box_h = box_dims
        bin_idx, pos_x, pos_y = int(position[0]), int(position[1]), int(position[2])

        if not (0 <= bin_idx < self.max_bins): return False, 0.0
        if not (0 <= pos_x < self.container_L and 0 <= pos_y < self.container_W): return False, 0.0
        if not (pos_x + box_l <= self.container_L and pos_y + box_w <= self.container_W): return False, 0.0

        footprint_heights = self.container_height_map[bin_idx, pos_x : pos_x + int(box_l), pos_y : pos_y + int(box_w)]
        if footprint_heights.size == 0: return False, 0.0
        base_z = float(np.max(footprint_heights))
        
        if base_z + box_h > self.container_H: return False, 0.0

        return True, base_z

    def step(self, action):
        self.steps_taken += 1
        bin_idx, pos_x, pos_y = int(action["position"][0]), int(action["position"][1]), int(action["position"][2])
        box_select_idx = action["box_select"]
        orientation_idx = action["orientation"]

        terminated = False
        reward = 0.0  
        box_successfully_placed = False

        if box_select_idx >= len(self.unpacked_boxes):
            # This should NEVER happen if the action mask is working correctly.
            # If this warning fires, it indicates a mask generation bug.
            logging.warning(
                f"[MASK BUG] box_select_idx={box_select_idx} out of range "
                f"for {len(self.unpacked_boxes)} unpacked boxes at step {self.steps_taken}."
            )
            return self._get_obs(), 0.0, False, False, self._get_info()

        selected_box_dict = self.unpacked_boxes[box_select_idx]
        selected_box_original_dims = (selected_box_dict['l'], selected_box_dict['w'], selected_box_dict['h'])
        oriented_dims = self._get_oriented_dimensions(selected_box_original_dims, orientation_idx)
        box_l, box_w, box_h = oriented_dims
        box_weight = selected_box_dict['weight']

        is_valid, base_z = self._is_valid_placement(oriented_dims, (bin_idx, pos_x, pos_y))

        if is_valid:
            new_weight = self.container_weight[bin_idx] + box_weight
            if new_weight > self.max_weight_per_container:
                return self._get_obs(), 0.0, terminated, False, self._get_info()

            was_bin_empty = not self.container_height_map[bin_idx].any()

            new_top_z = base_z + box_h
            self.container_height_map[bin_idx, pos_x : pos_x + int(box_l), pos_y : pos_y + int(box_w)] = new_top_z
            self.container_weight[bin_idx] = new_weight

            if was_bin_empty:
                self.bin_ever_opened[bin_idx] = True

            box_to_pack = self.unpacked_boxes.pop(box_select_idx)
            self.packed_boxes_info.append({
                'id': len(self.initial_boxes_dicts) - len(self.unpacked_boxes) - 1,
                'dict': box_to_pack, 'oriented_dims': oriented_dims,
                'pos': (float(pos_x), float(pos_y), float(base_z)), 'bin': bin_idx
            })
            # --- Check if we should penalize family mixing in this bin ---
            box_family_id = int(selected_box_dict['family_id'])
            should_penalize_mixing = False
            if box_family_id < self.max_families:
                # 1. Family is entering the bin for the first time if its state is currently 0:
                is_first_time_for_family = (self.mk_state[bin_idx, box_family_id] == 0)
                # 2. Other families are present in the bin:
                other_families_present = (np.sum(self.mk_state[bin_idx]) - self.mk_state[bin_idx, box_family_id]) > 0
                # 3. Penalize only when a family enters a mixed bin for the first time:
                should_penalize_mixing = is_first_time_for_family and other_families_present

            box_successfully_placed = True

            # Mark this bin as dirty for mask calculation
            self.bin_mask_dirty[bin_idx] = True

            self._update_plane_features_for_bin(bin_idx)
            self._update_mk_gk_for_bin(bin_idx)

            # -------------------------------------------------------------
            # REWARD CALCULATION (Pure Gap Reward + Thesis Constraints)
            # -------------------------------------------------------------
            curr_omega_t = self._calculate_global_fragmentation()
            curr_psi_t = self._calculate_global_imbalance()

            V_bin = float(self.container_L * self.container_W * self.container_H)
            box_vol = float(box_l * box_w * box_h)
            
            # We apply phi_cost to control the bin-opening penalty through the curriculum phases.
            bin_penalty = V_bin * self.phi_cost
            raw_gap_diff = box_vol - bin_penalty if was_bin_empty else box_vol
            r_geom = raw_gap_diff / V_bin

            # We use r_mix to replace the old split penalty (r_fam).
            # When self.phi_fam is 5.0, this translates to a -0.5 penalty per mixing event.
            r_mix = -0.1 if should_penalize_mixing else 0.0
            r_bal = self.prev_psi_t - curr_psi_t

            reward += r_geom + (self.phi_fam * r_mix) + (self.phi_bal * r_bal)

            self.prev_omega_t = curr_omega_t
            self.prev_psi_t = curr_psi_t

            if not self.unpacked_boxes:
                terminated = True

        truncated = self.steps_taken >= self.max_episode_steps
        observation = self._get_obs()
        info = self._get_info()
        info['success'] = box_successfully_placed

        if not terminated and not truncated and self.unpacked_boxes:
            if not info['action_mask'].any():
                terminated = True
                r_term = -self.phi_drop * len(self.unpacked_boxes)
                reward += r_term


        return observation, reward, terminated, truncated, info

