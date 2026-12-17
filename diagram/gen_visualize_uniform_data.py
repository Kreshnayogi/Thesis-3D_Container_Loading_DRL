import os
import sys
import json
import torch
import numpy as np

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
try:
    import torch_directml
    device = torch_directml.device(0)
except ImportError:
    pass

print(f"Using device: {device}")

target_instance = {
    "container_size": [100, 100, 100],
    "num_items": 100,
    "num_families": 5,
    "max_weight_per_container": 1000.0,
    "items": [
        {"item_id": 0, "l": 20, "w": 40, "h": 20, "weight": 13.867603512632618, "family_id": 2},
        {"item_id": 1, "l": 40, "w": 40, "h": 40, "weight": 26.50759893158486, "family_id": 4},
        {"item_id": 2, "l": 40, "w": 40, "h": 40, "weight": 28.942167306705322, "family_id": 2},
        {"item_id": 3, "l": 20, "w": 40, "h": 20, "weight": 12.837149065927692, "family_id": 2},
        {"item_id": 4, "l": 20, "w": 40, "h": 20, "weight": 15.957902027218822, "family_id": 1},
        {"item_id": 5, "l": 40, "w": 40, "h": 40, "weight": 27.207911469740772, "family_id": 4},
        {"item_id": 6, "l": 20, "w": 20, "h": 20, "weight": 14.025948104067247, "family_id": 3},
        {"item_id": 7, "l": 20, "w": 20, "h": 20, "weight": 10.806285989471201, "family_id": 4},
        {"item_id": 8, "l": 20, "w": 20, "h": 20, "weight": 13.00322336811463, "family_id": 3},
        {"item_id": 9, "l": 40, "w": 40, "h": 40, "weight": 33.67315702712239, "family_id": 4},
        {"item_id": 10, "l": 20, "w": 40, "h": 20, "weight": 14.756245313227936, "family_id": 2},
        {"item_id": 11, "l": 20, "w": 40, "h": 20, "weight": 15.827371276264982, "family_id": 4},
        {"item_id": 12, "l": 40, "w": 40, "h": 40, "weight": 34.171876463201826, "family_id": 2},
        {"item_id": 13, "l": 20, "w": 40, "h": 20, "weight": 13.560890579633384, "family_id": 2},
        {"item_id": 14, "l": 20, "w": 40, "h": 20, "weight": 15.438529070603433, "family_id": 4},
        {"item_id": 15, "l": 40, "w": 40, "h": 40, "weight": 34.17011392907283, "family_id": 0},
        {"item_id": 16, "l": 20, "w": 40, "h": 20, "weight": 14.056118940521417, "family_id": 1},
        {"item_id": 17, "l": 20, "w": 40, "h": 20, "weight": 14.914716700002131, "family_id": 2},
        {"item_id": 18, "l": 40, "w": 40, "h": 40, "weight": 31.88303128813447, "family_id": 3},
        {"item_id": 19, "l": 20, "w": 40, "h": 20, "weight": 14.365797164027018, "family_id": 0},
        {"item_id": 20, "l": 20, "w": 20, "h": 20, "weight": 13.620666404544842, "family_id": 2},
        {"item_id": 21, "l": 20, "w": 20, "h": 20, "weight": 13.304195488608503, "family_id": 3},
        {"item_id": 22, "l": 20, "w": 40, "h": 20, "weight": 13.108665716647007, "family_id": 2},
        {"item_id": 23, "l": 20, "w": 20, "h": 20, "weight": 12.826010346336481, "family_id": 3},
        {"item_id": 24, "l": 20, "w": 20, "h": 20, "weight": 13.33181078991828, "family_id": 0},
        {"item_id": 25, "l": 20, "w": 40, "h": 20, "weight": 13.689794845129558, "family_id": 3},
        {"item_id": 26, "l": 20, "w": 20, "h": 20, "weight": 13.825376632873324, "family_id": 0},
        {"item_id": 27, "l": 40, "w": 40, "h": 40, "weight": 27.143814888269112, "family_id": 2},
        {"item_id": 28, "l": 20, "w": 20, "h": 20, "weight": 13.25019703322182, "family_id": 0},
        {"item_id": 29, "l": 20, "w": 20, "h": 20, "weight": 12.463536819071543, "family_id": 2},
        {"item_id": 30, "l": 20, "w": 20, "h": 20, "weight": 13.765556485847299, "family_id": 4},
        {"item_id": 31, "l": 40, "w": 40, "h": 40, "weight": 32.73655897553234, "family_id": 2},
        {"item_id": 32, "l": 20, "w": 20, "h": 20, "weight": 12.287632614815925, "family_id": 0},
        {"item_id": 33, "l": 20, "w": 20, "h": 20, "weight": 12.925275914785837, "family_id": 2},
        {"item_id": 34, "l": 20, "w": 20, "h": 20, "weight": 13.946245204731005, "family_id": 0},
        {"item_id": 35, "l": 20, "w": 20, "h": 20, "weight": 13.001725484912152, "family_id": 4},
        {"item_id": 36, "l": 20, "w": 40, "h": 20, "weight": 15.874823723153545, "family_id": 4},
        {"item_id": 37, "l": 20, "w": 40, "h": 20, "weight": 13.2085059536621, "family_id": 2},
        {"item_id": 38, "l": 20, "w": 40, "h": 20, "weight": 12.838182705469805, "family_id": 2},
        {"item_id": 39, "l": 20, "w": 40, "h": 20, "weight": 14.146851911289156, "family_id": 3},
        {"item_id": 40, "l": 40, "w": 40, "h": 40, "weight": 32.11079578278853, "family_id": 0},
        {"item_id": 41, "l": 40, "w": 40, "h": 40, "weight": 33.69289247064169, "family_id": 2},
        {"item_id": 42, "l": 40, "w": 40, "h": 40, "weight": 33.39237358756607, "family_id": 4},
        {"item_id": 43, "l": 20, "w": 40, "h": 20, "weight": 12.803397584910662, "family_id": 2},
        {"item_id": 44, "l": 20, "w": 20, "h": 20, "weight": 12.773061784824197, "family_id": 2},
        {"item_id": 45, "l": 40, "w": 40, "h": 40, "weight": 28.952959900910756, "family_id": 0},
        {"item_id": 46, "l": 40, "w": 40, "h": 40, "weight": 30.46199578421327, "family_id": 2},
        {"item_id": 47, "l": 20, "w": 20, "h": 20, "weight": 11.314990452399028, "family_id": 0},
        {"item_id": 48, "l": 20, "w": 40, "h": 20, "weight": 13.116272727900474, "family_id": 2},
        {"item_id": 49, "l": 20, "w": 20, "h": 20, "weight": 12.518475644768712, "family_id": 2},
        {"item_id": 50, "l": 20, "w": 40, "h": 20, "weight": 15.514534137847562, "family_id": 0},
        {"item_id": 51, "l": 20, "w": 20, "h": 20, "weight": 10.467665757040475, "family_id": 4},
        {"item_id": 52, "l": 40, "w": 40, "h": 40, "weight": 30.206805148590682, "family_id": 0},
        {"item_id": 53, "l": 20, "w": 20, "h": 20, "weight": 12.755816716947601, "family_id": 0},
        {"item_id": 54, "l": 20, "w": 20, "h": 20, "weight": 11.136035649194362, "family_id": 0},
        {"item_id": 55, "l": 20, "w": 20, "h": 20, "weight": 10.635332134397595, "family_id": 0},
        {"item_id": 56, "l": 40, "w": 40, "h": 40, "weight": 31.977839015058375, "family_id": 3},
        {"item_id": 57, "l": 20, "w": 20, "h": 20, "weight": 12.020103005598994, "family_id": 0},
        {"item_id": 58, "l": 20, "w": 20, "h": 20, "weight": 14.01208700974858, "family_id": 4},
        {"item_id": 59, "l": 20, "w": 20, "h": 20, "weight": 13.704653328036047, "family_id": 2},
        {"item_id": 60, "l": 40, "w": 40, "h": 40, "weight": 26.482171714114866, "family_id": 4},
        {"item_id": 61, "l": 40, "w": 40, "h": 40, "weight": 31.536520717146942, "family_id": 3},
        {"item_id": 62, "l": 20, "w": 40, "h": 20, "weight": 14.814289162857303, "family_id": 4},
        {"item_id": 63, "l": 20, "w": 20, "h": 20, "weight": 13.632595535354657, "family_id": 2},
        {"item_id": 64, "l": 20, "w": 40, "h": 20, "weight": 16.817407731608192, "family_id": 0},
        {"item_id": 65, "l": 20, "w": 20, "h": 20, "weight": 10.860451693547255, "family_id": 2},
        {"item_id": 66, "l": 40, "w": 40, "h": 40, "weight": 33.50335619478743, "family_id": 4},
        {"item_id": 67, "l": 40, "w": 40, "h": 40, "weight": 26.495551570165546, "family_id": 2},
        {"item_id": 68, "l": 20, "w": 20, "h": 20, "weight": 13.051104628172538, "family_id": 2},
        {"item_id": 69, "l": 20, "w": 20, "h": 20, "weight": 11.297882713725365, "family_id": 2},
        {"item_id": 70, "l": 40, "w": 40, "h": 40, "weight": 33.83383729025378, "family_id": 2},
        {"item_id": 71, "l": 20, "w": 20, "h": 20, "weight": 14.073980597743983, "family_id": 3},
        {"item_id": 72, "l": 40, "w": 40, "h": 40, "weight": 28.460682164284616, "family_id": 3},
        {"item_id": 73, "l": 20, "w": 40, "h": 20, "weight": 15.920682944354683, "family_id": 3},
        {"item_id": 74, "l": 40, "w": 40, "h": 40, "weight": 26.404495598340134, "family_id": 2},
        {"item_id": 75, "l": 20, "w": 40, "h": 20, "weight": 15.62715359300152, "family_id": 2},
        {"item_id": 76, "l": 40, "w": 40, "h": 40, "weight": 34.500434994436226, "family_id": 2},
        {"item_id": 77, "l": 20, "w": 40, "h": 20, "weight": 12.842241420778496, "family_id": 2},
        {"item_id": 78, "l": 40, "w": 40, "h": 40, "weight": 29.471412136709926, "family_id": 3},
        {"item_id": 79, "l": 20, "w": 20, "h": 20, "weight": 11.550994470054842, "family_id": 4},
        {"item_id": 80, "l": 40, "w": 40, "h": 40, "weight": 27.14751583696305, "family_id": 4},
        {"item_id": 81, "l": 20, "w": 20, "h": 20, "weight": 11.48075189403292, "family_id": 0},
        {"item_id": 82, "l": 20, "w": 40, "h": 20, "weight": 16.426216745390878, "family_id": 2},
        {"item_id": 83, "l": 40, "w": 40, "h": 40, "weight": 31.04919252841489, "family_id": 2},
        {"item_id": 84, "l": 40, "w": 40, "h": 40, "weight": 33.93598795283685, "family_id": 2},
        {"item_id": 85, "l": 20, "w": 20, "h": 20, "weight": 11.333182882123428, "family_id": 3},
        {"item_id": 86, "l": 20, "w": 40, "h": 20, "weight": 16.17333685201771, "family_id": 4},
        {"item_id": 87, "l": 20, "w": 20, "h": 20, "weight": 11.748145782817591, "family_id": 2},
        {"item_id": 88, "l": 20, "w": 20, "h": 20, "weight": 14.092401321646864, "family_id": 3},
        {"item_id": 89, "l": 20, "w": 40, "h": 20, "weight": 16.94998671055852, "family_id": 0},
        {"item_id": 90, "l": 20, "w": 20, "h": 20, "weight": 12.99708081310171, "family_id": 0},
        {"item_id": 91, "l": 40, "w": 40, "h": 40, "weight": 29.618380770878193, "family_id": 3},
        {"item_id": 92, "l": 20, "w": 20, "h": 20, "weight": 11.1287721415661, "family_id": 0},
        {"item_id": 93, "l": 20, "w": 40, "h": 20, "weight": 14.870582795424836, "family_id": 4},
        {"item_id": 94, "l": 20, "w": 20, "h": 20, "weight": 13.144170750353165, "family_id": 3},
        {"item_id": 95, "l": 20, "w": 40, "h": 20, "weight": 13.136303706625121, "family_id": 4},
        {"item_id": 96, "l": 40, "w": 40, "h": 40, "weight": 31.02662345297621, "family_id": 2},
        {"item_id": 97, "l": 20, "w": 20, "h": 20, "weight": 10.850113997531912, "family_id": 0},
        {"item_id": 98, "l": 20, "w": 20, "h": 20, "weight": 11.547328175787577, "family_id": 2},
        {"item_id": 99, "l": 40, "w": 40, "h": 40, "weight": 27.145843032586864, "family_id": 4}
    ]
}

print(f"Target Instance: N={len(target_instance['items'])}, Families={target_instance['num_families']}")

models_to_run = [
    ("Evers Baseline", os.path.join(base_dir, "Evers_Baseline", "saved_models_evers_baseline"), True, "evers_uniform.json"),
    ("Model 1", os.path.join(base_dir, "saved_models_model2_300epochs"), False, "m1_uniform.json"),
    ("Model 2", os.path.join(base_dir, "saved_models_model1_300epochs"), True, "m2_uniform.json"),
    ("Model 3", os.path.join(base_dir, "Proposed_Method_Batched", "saved_models_model4"), False, "m3_uniform.json"),
    ("Model 4", os.path.join(base_dir, "Proposed_Method_Batched", "saved_models_model5"), True, "m4_uniform.json") # strict mask = true
]

# We dynamically create a wrapper around evaluate_model_batched that intercepts the 'envs'
# before they are discarded by reading validate.py and executing a patched version of it.
import copy
for name, model_dir, strict_mask, out_filename in models_to_run:
    print(f"\nProcessing {name}...")
    
    # Reload sys.modules if needed to switch between Evers and Proposed
    for mod in list(sys.modules.keys()):
        if mod.startswith('models') or mod.startswith('envs') or mod == 'validate':
            del sys.modules[mod]
            
    is_evers = "evers" in name.lower()
    src_dir = os.path.join(base_dir, "Evers_Baseline") if is_evers else os.path.join(base_dir, "Proposed_Method_Batched")
    
    if sys.path[0] != src_dir:
        sys.path.pop(0)
        sys.path.insert(0, src_dir)
        
    import models.policy as temp_mod
    PolicyNetwork = temp_mod.PolicyNetwork
    
    # Read validate.py
    validate_path = os.path.join(src_dir, "validate.py")
    with open(validate_path, "r") as f:
        code = f.read()
    
    # Patch the return statement of evaluate_model_batched to return envs as well!
    patched_code = code.replace("return avg_metrics, metrics_list", "return avg_metrics, metrics_list, envs")
    
    # Execute the patched code in a new namespace
    namespace = {}
    namespace['__file__'] = validate_path
    exec(patched_code, namespace)
    evaluate_model_batched = namespace['evaluate_model_batched']

    policy_net = PolicyNetwork().to(device)
    checkpoint_path = os.path.join(model_dir, "ppo_policy.pth")
    policy_net.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False))
    policy_net.eval()
    
    # Run the patched evaluation
    # We must deepcopy the target instance so it's fresh for every model
    avg, d_list, returned_envs = evaluate_model_batched(policy_net, [copy.deepcopy(target_instance)], device, strict_family_mask=strict_mask)
    env = returned_envs[0]
    
    print(f"Packed {len(env.packed_boxes_info)} boxes. Total FUR: {avg['family_utilization_ratio']:.2%}")
    
    # Convert packed_boxes_info to visualize_grid JSON format
    bins_list = []
    for b_idx in range(env.max_bins):
        items_in_bin = [b for b in env.packed_boxes_info if b['bin'] == b_idx]
        if not items_in_bin:
            continue
            
        bin_data = {"items": []}
        for b in items_in_bin:
            d = b['dict']
            bin_data['items'].append({
                "l": b['oriented_dims'][0],
                "w": b['oriented_dims'][1],
                "h": b['oriented_dims'][2],
                "family_id": d['family_id'],
                "position": b['pos']
            })
            
        bins_list.append(bin_data)
        
    out_path = os.path.join(base_dir, "diagram", out_filename)
    with open(out_path, "w") as f:
        json.dump({"bins": bins_list}, f, indent=2)
    print(f"Saved to {out_path}")

print("All done!")
