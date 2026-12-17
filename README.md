# Curriculum-Guided Deep RL for 3D Multi-Container Loading (Family Unity & Load Balancing)

An undergraduate thesis framework (Universitas Gadjah Mada, 2026) extending Transformer-based Deep Reinforcement Learning for **multi-container logistics packing**—formally the **3D Homogeneous Multi-Container Loading Problem (3D-HMCLP)** in first-mile supply chains. Previous DRL packing architectures optimize pure geometric space utilization, making them "logically blind" to real-world operational constraints. Built with **PyTorch**, **Gymnasium**, and **Numba**, this framework bridges that gap by jointly handling **Family Unity** (keeping items from the same customer order or product family together) and **3D Center of Gravity load balancing** alongside strict weight limits and **3-point vertical base support**, using **Relational Action Masking** and a **5-Phase State-Complexity Curriculum** trained with **PPO**.

![3D Packing Visualization Comparison](new_diagram/visualize_grid_uniform_preview.jpg)
*Zero-shot packing comparison on a representative 100-item, 5-family uniform instance across 6 containers (color = product family). Unmasked models mix families to chase density (25–80% FUR), whereas hard-masked models (Models 2 & 4) form clean monochromatic family blocks up to 100% FUR.*

## Architecture

```mermaid
flowchart LR
    A["Container State (100x100x7 → 20x20 Patches + mk + gk)"] --> B["Dual Transformer Encoders (d=128)"]
    C["Unpacked Items (l, w, h, weight, family_id)"] --> B
    B --> D["Container Decoder (ac)"]
    D --> E["Position Decoder (ap)"]
    E --> F["Selection Decoder (as)"]
    F --> G["Orientation Decoder (ao)"]
    G --> H["Numba 3-Point Support & Family Masking → PPO"]
```

## Key Design Highlights

- **Logically & Physically Aware State Space:** Extends pure geometric packing baselines ([Que et al., 2023](https://www.sciencedirect.com/science/article/abs/pii/S0957417422021716); [Evers & Schyns, 2024](https://orbi.uliege.be/bitstream/2268/304690/1/abstract_ESICUP.pdf)) by augmenting each container's $100 \times 100 \times 7$ height/surface map (compressed via mask-aware $5 \times 5$ patch argmax on $e_l \times e_w$ into $20 \times 20$ patches) with a binary **Family Occupancy Vector ($m_k$)** and continuous **3D Center of Gravity ($g_k$)**.
- **Container-First Hierarchical Decoding:** Decouples global container routing ($a_c$) from local $20 \times 20$ spatial positioning ($a_p$), pointer-style item selection ($a_s$), and vertically stable Z-axis orientation ($a_o \in \{0^\circ, 90^\circ\}$), cutting spatial attention scope from $K \times L \times W$ to a single container.
- **Multi-Layered Action Masking & Composite Reward:** Enforces bounds, weight capacity, and **Numba `@njit`-accelerated 3-point non-collinear base support** across all models, plus a **Hard Dynamic Family Unity Mask** (Models 2 & 4). Trained with PPO using a penalty-based composite reward balancing container activation ($\phi_{\text{cost}}=1.0$), event-driven family mixing ($\phi_{\text{fam}}=0.5$), potential-based CoG improvement ($\phi_{\text{bal}}=10.0$), and terminal unpacked penalty ($\phi_{\text{drop}}=10.0$).
- **5-Phase State-Complexity Curriculum (300 Epochs):** Keeps hard constraints active from Epoch 1 while scaling instance complexity every 60 epochs (`16` instances/epoch): **Phase 1 (`N=10`, 2 fam)** → **Phase 2 (`N=20`, 3 fam)** → **Phase 3 (`N=30`, 4 fam)** → **Phase 4 (`N=40`, 5 fam)** → **Phase 5 (`N=50`, 5 fam)**.
- **Consumer-GPU Engineering (AMD RX 5500 XT / PyTorch-DirectML):** CPU-isolated Numba physics with `ThreadPoolExecutor` hybrid parallelism, scatter-free network layers (`nn.Linear` + broadcast one-hot reductions), 6D→5D mask flattening, compact pre-sliced rollout masks, and dynamic item slicing.

## Zero-Shot Benchmark Results (`N = 100` Uniform Industrial Suite)

Evaluated zero-shot on **20 modular Physical Internet instances** (`20×20×20`, `20×40×20`, `40×40×40` boxes in `100×100×100` containers) scaled to **`N = 100` items** (double the maximum training length `N = 50`) across 2 to 5 families:

| Model Configuration | Checkpoint Directory | Container Cost (↓) | FUR (↑) | LBD (↓) |
| :--- | :--- | :---: | :---: | :---: |
| **Evers Baseline** (Pure Geometric) | `saved_models_evers_baseline/` | **6.35** | 65.24% | 0.3588 |
| **Model 1** (No Fam Mask, No Curr) | `saved_models_model2/` | 6.40 | 65.46% | 0.3625 |
| **Model 2** (Fam Mask, No Curr) | `saved_models_model1/` | 6.75 | 85.35% | **0.3447** |
| **Model 3** (No Fam Mask, Curr) | `saved_models_model3/` | **6.35** | 64.87% | 0.3609 |
| **Model 4** (Fam Mask, Curr — Proposed) | `saved_models_model4/` | 7.00 | **90.51%** | 0.3508 |

| Family Utilization Ratio across 2–5 Families | Container Cost across 2–5 Families |
| :---: | :---: |
| ![Uniform FUR](new_diagram/sec63_fig1_uniform_fur.png) | ![Uniform Container Cost](new_diagram/sec63_fig2_uniform_cc.png) |

| Load Balance Deviation across 2–5 Families | Actor Policy Loss: Curriculum vs. Full-Scale Shock |
| :---: | :---: |
| ![Uniform LBD](new_diagram/sec63_fig3_uniform_lbd.png) | ![Policy Loss](new_diagram/sec61_fig2_policy_loss.png) |

**Key Takeaways:**
- **Soft scalar penalties alone fail:** Models 1 and 3 absorb the mixing penalty to stay dense (~65% FUR overall, dropping to ~50% at 5 families—with Evers Baseline at `48.88%`), behaving almost identically to the pure geometric Evers Baseline.
- **Density vs. cohesion trade-off (with a load-balance bonus):** Hard masking trades `+0.40` to `+0.65` containers on `N = 100` for `+20%` to `+25%` higher FUR, and spreading boxes flatter across containers organically lowers (improves) 3D Center of Gravity deviation compared to taller unmasked stacks.
- **Tunable operational profiles & smoother training:** Model 4 maintains **`86.89%` FUR** even at 5 families while avoiding Model 2's massive early policy-loss spike at `N = 50`; operators can choose **Model 2** for balanced fleet cost + lowest LBD, or **Model 4** for peak shipment consolidation.

## Repository Structure

| Path | Description |
| :--- | :--- |
| [`Proposed_Method/`](Proposed_Method/) | Core multi-objective Transformer PPO framework (`envs/`, `models/`, `train.py`, `validate.py`, `evaluate.py`, `test.py`) |
| [`Evers_Baseline/`](Evers_Baseline/) | Pure geometric multi-container DRL baseline implementation |
| `saved_models_*/` | Pretrained PPO Actor/Critic weights, training logs, validation curves, and evaluation JSONs (see mapping table above) |
| [`diagram/`](diagram/) & [`new_diagram/`](new_diagram/) | Plotting scripts, 3D container visualizers, and generated thesis figures |
| [`uniform_test_instances.json`](uniform_test_instances.json) | Fixed 20-instance `N = 100` Uniform Industrial Benchmark dataset |

## Tech Stack

`Python` · `PyTorch` · `Gymnasium` · `Numba (@njit)` · `NumPy` · `Matplotlib` · `PyYAML` · `PPO` · `Transformers`

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r Proposed_Method/requirements.txt
   pip install numba
   ```
   *(Auto-detects CUDA, DirectML on AMD/Intel Windows GPUs, Apple MPS, or CPU.)*

2. **Run training, evaluation, or inference:**
   - **Train Proposed Model 4 (Curriculum + Hard Family Mask):**
     ```bash
     cd Proposed_Method
     python train.py --model_type 5 --epochs 300 --instances_per_epoch 16 --save_path ../saved_models_model4
     ```
     *(`--model_type` flags: `1` = Hard Mask No Curr, `2` = Soft Penalty No Curr, `4` = Soft Penalty + Curr, `5` = Hard Mask + Curr.)*
   - **Train Pure Geometric Baseline:**
     ```bash
     cd Evers_Baseline
     python train.py --epochs 300 --instances_per_epoch 16
     ```
   - **Run Single-Instance Inference:**
     ```bash
     cd Proposed_Method
     python test.py --policy_model_path ../saved_models_model4/ppo_policy.pth --num_boxes 50 --strict_mask
     ```
   - **Regenerate Benchmark Plots & 3D Packing Grid:**
     ```bash
     python diagram/generate_section_6_3_plots.py
     python diagram/visualize_grid_uniform_swapped.py
     ```

---

**Author:** Kreshnayogi Dava Berliansyach (Department of Computer Science and Electronics, Universitas Gadjah Mada)
