# Related Work & Discussion Notes for CMP 728 Final Report

This document synthesizes the methodological positioning of our reproduced anchor paper (**Schwaiger et al., `arXiv:2610.02974`**) relative to the two contemporary 2026 off-road traversability systems recommended in proposal feedback:
1. **TravSUITE** — Triest et al., *Robotics: Science and Systems (RSS)*, 2026 (`rss22/p070.pdf`).
2. **TerraFormer** — Viswanath et al., `arXiv:2607.23743v3`, 2026.

---

## 1. Side-by-Side Architectural & Supervision Comparison

| Dimension | Language-Prior vMF (Schwaiger et al., `arXiv:2610.02974`) | TravSUITE (Triest et al., RSS 2026) | TerraFormer (Viswanath et al., `arXiv:2607.23743`) |
| :--- | :--- | :--- | :--- |
| **Inference Inputs** | Monocular RGB image (or VLM-embedded 3D point cloud / orthophoto) | Multi-frame LiDAR + RGB + IMU + LiDAR-inertial odometry | Ego RGB-LiDAR BEV grid + vehicle pose + geo-aligned aerial/satellite orthophoto |
| **Supervision Signal** | Open-language pairwise rules (Stage 1) + sparse human pairwise preferences (`24–96` comparisons, Stage 2) | Annotation-free expert driving trajectories (MaxEntIRL + speed EMD) + hindsight map inpainting | Annotation-free multi-scan accumulated LiDAR geometry + traversed robot trajectory footprint |
| **Backbone & Capacity** | **Frozen ReSiReg Mini VLM** (25M vision path); trains only **`8,209` vMF prototype parameters** | Frozen `RADIOv3` + `Talk2Dino` voxel features fed into a **trained multi-head 3D/BEV ResNet-UNet** | **End-to-end trained SegFormer-B5** (`MiT-B5` + deconvolutional decoder) |
| **Cold-Start / New Embodiment** | **Zero-shot ready** from commonsense language prior; adapts in seconds from `16–64` images without driving | Requires hours (~100k frames) of physical expert traversal logs on the target vehicle | Requires full traversal logs with dense LiDAR mapping and co-registered aerial imagery |
| **Occlusion & Spatial Horizon** | Scores visible patches independently (no spatial inpainting unless coupled with an external mapper) | **Inpaints occluded local terrain** across a `100m × 100m` (`0.4m`) BEV grid | **Completes occluded far-field terrain** across a `100m × 100m` (`0.4m`) horizon via aerial priors |
| **Uncertainty & Risk Representation** | Point expectation $s(x) = \sum_k \pi_k(x) t_k$; **responsibility entropy $H(\pi)$ calibrated globally via $\kappa_{\text{img}}$** | **Per-cell categorical cost & speed distributions** evaluated via deploy-time **CVaR** | 4-class softmax probabilities mapped to deterministic A* planning costs |

---

## 2. Draft Paragraphs for the Final Report (4–6 Pages)

### A. For *Related Work* — Experience-Driven Self-Supervision vs. Language-Bootstrapped Preferences
> Recent off-road traversability estimators address the high cost of dense pixel-level semantic annotation through two complementary paradigms: *hindsight self-supervision from robot experience* and *weakly supervised human preference learning*. On the self-supervised side, **TravSUITE** (Triest et al., 2026) eliminates human labels by combining Maximum Entropy Inverse Reinforcement Learning (MaxEntIRL) and categorical speed-distribution learning over expert driving trajectories with a multi-modal hindsight map-inpainting objective over 3D voxel/BEV grids enriched with `RADIOv3` and `Talk2Dino` foundation-model features. Extending self-supervision beyond local sensor range, **TerraFormer** (Viswanath et al., 2026) fuses onboard RGB-LiDAR BEV elevation statistics with overhead aerial imagery in a SegFormer-B5 architecture, generating dense `100m × 100m` supervision automatically from accumulated multi-scan LiDAR roughness and overriding compliant vegetation (e.g., tall grass) wherever the robot's physical footprint traversed. While both systems scale effectively once hours of multi-sensor traversal logs and accurate odometry are available, they face a *cold-start and safety bottleneck*: physical experience cannot safely cover lethal negative hazards (e.g., ditches, deep water, rigid obstacles) via traversal, and learned behavioral costs remain tied to the data-collection platform. In contrast, **W-RIZZ** (Schreiber et al., 2024) and our reproduced anchor method (**Schwaiger et al., 2026**) supervise traversability through *relative pairwise human comparisons*, enabling explicit supervision of untraversable hazards without physical risk, while Schwaiger et al. further bootstrap few-shot adaptation (`24–96` comparisons) from a zero-shot natural-language prior in a frozen vision-language feature space.

### B. For *Methodology / Discussion* — Regularizing Weak Supervision: Auxiliary Inpainting vs. Frozen VLM Prototypes
> Comparing TravSUITE with our vMF prototype formulation highlights two distinct architectural remedies for learning under weak traversability supervision. Triest et al. (2026) show empirically that supervising a high-capacity spatial UNet with sparse trajectory/IRL signals alone degrades costmap stability and planning accuracy, requiring dense multi-modal hindsight inpainting (`L_M`) as an auxiliary structural regularizer. Schwaiger et al. (2026) address the same supervision bottleneck from the opposite direction: rather than regularizing a large spatial decoder with auxiliary dense prediction tasks, they keep the dense 25M-parameter **ReSiReg Mini** vision-language encoder—itself distilled from `C-RADIOv3` (the same `RADIOv3` foundation-model family leveraged in TravSUITE)—completely frozen, restricting adaptation to an `8.2k`-parameter von Mises–Fisher (vMF) prototype mixture. Within this low-capacity head, spherical $k$-means language anchoring and **unsupervised entropy-based concentration transfer ($\kappa_{\text{text}} \to \kappa_{\text{img}}$)** serve as the key inductive biases preventing prototype collapse or flat responsibility contraction in the ultra-low-annotation regime.

### C. For *Limitations & Future Directions* — Occlusions, Long-Horizon Context, and Distributional Risk (CVaR)
> Situating the vMF prototype estimator alongside TravSUITE and TerraFormer also clarifies three system-level limitations of patch-wise VLM preference learning:
> 1. **Occlusions and Myopic Visibility:** Because $s(x) = \pi(x)^\top t$ evaluates each visible image patch (or reconstructed 3D point) independently, it cannot infer terrain hidden behind vegetation or terrain crests. Integrating vMF prototype scoring as a lightweight traversability readout atop TravSUITE-style temporal voxel inpainting—or applying it to geo-registered aerial orthophoto features as explored qualitatively by Schwaiger et al. and structurally fused with ego LiDAR by TerraFormer—would bridge zero-shot preference adaptation with occlusion-resilient long-horizon planning.
> 2. **Physical Compliance Disambiguation:** Purely visual VLM features can conflate visually similar compliant and rigid vegetation unless explicitly disambiguated by target-domain preference pairs, whereas TerraFormer and TravSUITE directly observe physical traversability via hindsight robot footprints and expert traversal speeds.
> 3. **From Global Entropy Calibration to Per-Patch Risk (CVaR):** In our **Experiment B** ablation, responsibility entropy $H(\pi(x; \kappa))$ is matched *globally* across unlabeled patches to calibrate assignment sharpness across the vision-language modality gap, yet inference collapses the mixture into its expected utility $s(x) = \sum_{k=1}^K \pi_k(x) t_k$. TravSUITE demonstrates that maintaining full categorical cost distributions and planning under **Conditional Value-at-Risk (CVaR)** substantially reduces out-of-distribution collisions. Because the vMF head already defines a discrete probability distribution $\{\pi_k(x)\}_{k=1}^K$ over prototype utilities $\{t_k\}_{k=1}^K$ at zero extra parameter cost, computing per-patch mixture variance $\operatorname{Var}[t \mid x] = \sum_k \pi_k(x)(t_k - s(x))^2$ or lower-tail traversability CVaR is a natural extension for risk-aware field deployment.

---

## 3. Ready-to-Use BibTeX Entries

```bibtex
@article{schwaiger2026traversability,
  title   = {From Language Priors to Field Adaptation: Preference Learning for Traversability Estimation},
  author  = {Schwaiger, Simon and Seyser, David and Scherl, Alessandro and Ajanovi{\'c}, Zlatan and W{\"o}ber, Wilfried and Steinbauer-Wagner, Gerald},
  journal = {arXiv preprint arXiv:2610.02974},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.02974}
}

@article{schwaiger2026resireg,
  title   = {{ReSiReg}: Towards Spatially Consistent Semantics in Language-Conditioned Robotic Tasks},
  author  = {Schwaiger, Simon and Seyser, David and Scherl, Alessandro and W{\"o}ber, Wilfried and Steinbauer-Wagner, Gerald},
  journal = {arXiv preprint arXiv:2606.19088},
  year    = {2026},
  url     = {https://arxiv.org/abs/2606.19088}
}

@article{schreiber2024wrizz,
  title   = {{W-RIZZ}: A Weakly-Supervised Framework for Relative Traversability Estimation in Mobile Robotics},
  author  = {Schreiber, Andre and Sivakumar, Arun N. and Du, Peter and Gasparino, Mateus V. and Chowdhary, Girish and Driggs-Campbell, Katherine},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {9},
  number  = {6},
  pages   = {5623--5630},
  year    = {2024},
  doi     = {10.1109/LRA.2024.3396095}
}

@inproceedings{triest2026travsuite,
  title     = {{TravSUITE}: Traversability via Self-Supervised, Uncertainty-Aware {IRL} and Terrain Estimation},
  author    = {Triest, Samuel and Shaban, Amirreza and Fan, David D. and Wang, Wenshan and Scherer, Sebastian},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2026},
  address   = {Sydney, Australia},
  url       = {https://www.roboticsproceedings.org/rss22/p070.pdf}
}

@article{viswanath2026terraformer,
  title   = {Learning Traversability for Long Horizon Off-Road Navigation},
  author  = {Viswanath, Kasi and Gregory, Jason M. and Kolhe, Shaunak and Saripalli, Srikanth},
  journal = {arXiv preprint arXiv:2607.23743},
  year    = {2026},
  url     = {https://arxiv.org/abs/2607.23743}
}
```
