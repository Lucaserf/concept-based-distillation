# Concept-Based Distillation: Transferring Model Interpretability via Testing with Concept Activation Vector Matching

Official repository for:

> **Concept-Based Distillation: Transferring Model Interpretability via Testing with Concept Activation Vector Matching**  
> Luca Serfilippi, Pedro A. Moreno-Sánchez, Armir Bujari, Antonio Corradi, and Javier Del Ser

> [!NOTE]
> **Code Availability:** The complete implementation, training pipelines, and artifact-reproduction scripts will be publicly released in this repository following the completion of the editorial process. In the meantime, the codebase will be made available upon **reasonable request** via email to Luca Serfilippi at [luca.serfilippi@unibo.it](mailto:luca.serfilippi@unibo.it).

---

## Overview

Traditional Knowledge Distillation (KD) transfers predictive performance from a large teacher model to a compact student model, yet often fails to preserve the teacher's internal semantic reasoning. **Concept-Based Distillation (Concept KD)** integrates Testing with Concept Activation Vectors (TCAV) directly into the distillation objective via a dual-alignment loss:

$$\mathcal{L}_{\text{total}} = (1 - \alpha)\,\mathcal{L}_{\text{CE}} + \alpha\,\mathcal{L}_{\text{KD}} + \lambda_{\text{TCAV}}\,\mathcal{L}_{\text{TCAV}} + \lambda_{\text{CAV}}\,\mathcal{L}_{\text{CAV}}$$

- **CAV Direction Alignment ($\mathcal{L}_{\text{CAV}}$):** Computes closed-form differentiable Signal CAVs in a single forward pass and minimizes the cosine distance between teacher and student concept directions in matched latent layers.
- **TCAV Intensity Matching ($\mathcal{L}_{\text{TCAV}}$):** Penalizes the Root Mean Squared Error (RMSE) between teacher and student directional sensitivities ($\nabla_{A_l} h_k \cdot \text{CAV}_{c,l}$), stabilizing concept explanations throughout training.

Upon release, this repository will reproduce all experiments across **4 benchmarks** spanning text and vision modalities as well as convolutional and transformer architectures (**GoEmotions BERT-tiny**, **Elements MobileNetV1**, **Elements ViT-tiny**, and **CelebA + LFWA ViT-tiny**), comparing **Concept KD** against **Response KD**, **Feature KD** (PKD / Attention Transfer), and **Exp-KD** across **5 random seeds (`0–4`)**.

---

## Benchmarks Covered (Table 1)

| Benchmark | Modality | Train (% pos.) | Validation (% pos.) | Test (% pos.) | Concepts (+ / −) | Samples / Concept |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **GoEmotions** | Text | 5,658 (50.0%) | 2,799 (68.7%) | 2,770 (66.8%) | 16 (10 / 6) | 200 |
| **Elements** | Synthetic images | 25,600 (50.3%) | 7,680 (49.8%) | 400 (52.5%) | 12 (6 / 6) | 64 |
| **CelebA + LFWA** | Face images | 25,600 (50.0%) | 7,680 (50.0%) | 400 (50.0%) | 7 (4 / 3) | 64 |

---

## Planned Repository Structure

The following codebase structure will be published here upon completion of the editorial process:

```text
concept-based-distillation/
├── README.md                              # Documentation and replication guide
├── LICENSE                                # MIT License
├── requirements.txt                       # Python dependencies
├── src/
│   ├── datasets/
│   │   ├── goemotions.py                  # GoEmotions binary sentiment + 16-concept extraction & eval sampling
│   │   ├── elements.py                    # Elements synthetic dataset + CelebA/LFWA cross-dataset loader
│   │   └── elements_generator/            # Synthetic multi-object image rendering primitives
│   ├── cav/
│   │   ├── text_cav.py                    # Signal CAV / TCAV engine for BERT models
│   │   └── vision_cav.py                  # Signal CAV / TCAV engine for MobileNetV1 and ViT models
│   ├── training/
│   │   ├── train_goemotions_bert.py       # Teacher & Student distillation for GoEmotions (BERT-tiny)
│   │   ├── train_elements_mobilenet.py    # Teacher & Student distillation for Elements (MobileNetV1)
│   │   ├── train_elements_vit.py          # Teacher & Student distillation for Elements (ViT-tiny)
│   │   └── train_celeba_vit.py            # Teacher & Student distillation for CelebA (ViT-tiny)
│   ├── evaluation/
│   │   ├── alignment_utils.py             # Pairwise CAV cosine & TCAV intensity RMSE utilities
│   │   ├── evaluate_alignment.py          # Post-hoc alignment evaluation (Table 4, Figures 11–12)
│   │   └── evaluate_tcav_evolution.py     # Checkpoint TCAV intensity evolution (Figures 4–6, Table 6)
│   └── visualization/
│       ├── paper_style.py                 # Unified STIX publication plotting style
│       ├── plot_training_curves.py        # Figure 3 (1×4) & Figures 7–10 (Appendix B 1×3 curves)
│       ├── plot_alignment_heatmaps.py     # Figures 11 & 12 (Appendix C per-concept heatmaps)
│       ├── plot_tcav_evolution.py         # Figures 4, 5, 6 (per-concept TCAV checkpoint trajectories)
│       └── export_tables.py               # Tables 3, 4, and 6 in CSV and LaTeX (.tex)
└── scripts/
    ├── run_experiments.py                 # Unified CLI launcher for all benchmarks, methods, and seeds
    ├── dataset_stats.py                   # Computes and prints Table 1 dataset & concept statistics
    └── reproduce_paper_artifacts.py       # One-command generation of all paper tables & figures from outputs/
```

---

## Mapping Between Paper Artifacts and Code (Upon Release)

| Paper Element | Description | Generating Script(s) |
| :--- | :--- | :--- |
| **Table 1** | Dataset and concept split statistics | `scripts/dataset_stats.py` |
| **Tables 2 & 5** | Hyperparameters and baseline configurations | `scripts/run_experiments.py` |
| **Table 3** | Peak classification accuracy across benchmarks (5 seeds) | `src/visualization/export_tables.py` |
| **Table 4** | Macro-averaged CAV cosine distance & TCAV RMSE | `src/evaluation/evaluate_alignment.py` → `src/visualization/export_tables.py` |
| **Figure 3** | 1×4 Evaluation TCAV distillation loss trajectories | `src/visualization/plot_training_curves.py` |
| **Figures 4, 5, 6** | Per-concept TCAV intensity evolution across checkpoints | `src/evaluation/evaluate_tcav_evolution.py` → `src/visualization/plot_tcav_evolution.py` |
| **Figures 7–10** | Appendix B: Validation accuracy, CE loss, and TCAV loss curves | `src/visualization/plot_training_curves.py` |
| **Figures 11 & 12** | Appendix C: Per-concept CAV cosine & TCAV RMSE heatmaps | `src/evaluation/evaluate_alignment.py` → `src/visualization/plot_alignment_heatmaps.py` |
| **Table 6** | Appendix D: Scale-invariant relative TCAV alignment (Pearson $r$) | `src/evaluation/evaluate_tcav_evolution.py` → `src/visualization/export_tables.py` |

---

## Contact & Early Access

For reviewers or researchers requesting access to the codebase prior to public release, please contact:

- **Luca Serfilippi** — [luca.serfilippi@unibo.it](mailto:luca.serfilippi@unibo.it)
