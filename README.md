# Predictive Virtual Tensor Paging (P-VTP)

**Amortized Test-Time Adaptation for Quantized Large Language Models**

![License](https://img.shields.io/badge/license-MIT-blue)
![Python](https://img.shields.io/badge/python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![Status](https://img.shields.io/badge/status-active-success)
![Research](https://img.shields.io/badge/type-research-purple)

---

## Overview

Predictive Virtual Tensor Paging (P-VTP) is a memory-efficient architecture for dynamic test-time adaptation in quantized Large Language Models (LLMs).

Traditional Test-Time Training (TTT) relies on runtime gradient descent and activation graph caching, introducing severe memory overhead, latency penalties, and incompatibility with highly quantized deployment environments.

P-VTP replaces iterative runtime optimization with a lightweight feed-forward Meta-Synthesizer that generates bounded low-rank adaptation pages directly from sequence statistics.

The architecture is designed for:

* Dynamic adaptation
* Quantized inference
* Edge deployment
* Multi-tenant serving
* Long-context inference
* Memory-constrained environments

---

## Research Status

### Experimentally Verified

* Quantized 4-bit Qwen1.5-7B integration
* Memory scaling benchmarks
* Rank ablation benchmarks
* OOD stability evaluation
* Spectral gating verification
* Topological isolation analysis
* Dynamic low-rank injection
* Latency profiling on NVIDIA T4

### Ongoing Evaluation

* 1B-token distillation pipeline
* LongBench evaluation
* RULER evaluation
* GSM8K evaluation
* MMLU evaluation
* Large-scale adaptation-quality benchmarking

---

## Motivation

Standard Test-Time Training introduces a fundamental bottleneck:

```math
W_{t+1}=W_t-\eta\nabla\mathcal{L}
```

Runtime optimization requires:

* Backpropagation during inference
* Activation graph retention
* Increased VRAM consumption
* Poor compatibility with quantized execution
* Cross-tenant contamination risks

These limitations prevent practical deployment in modern serving systems.

P-VTP amortizes the optimization process by replacing iterative gradient updates with direct feed-forward adaptation.

```math
\Delta W = f(\mu(X))
```

where:

* X = input sequence
* μ(X) = temporal variance representation
* f(·) = Meta-Synthesizer

---

## Architecture

```text
Input Sequence
       │
       ▼
Variance Extraction μ(X)
       │
       ▼
Meta-Synthesizer
       │
       ▼
Spectral Gate
       │
       ▼
Low-Rank Update (WA, WB)
       │
       ▼
Virtual Tensor Page
       │
       ▼
Frozen Quantized LLM
       │
       ▼
Adapted Output
```

---

## Key Contributions

### 1. Amortized Test-Time Optimization

Instead of solving optimization iteratively during inference, P-VTP learns a direct mapping from sequence statistics to low-rank adaptation parameters.

This eliminates runtime autograd execution.

---

### 2. Topological State Isolation

The base model remains frozen.

Each sequence receives an isolated adaptation page:

```math
Y_i = X_iW_{static}+X_i(W_{A,i}W_{B,i})
```

yielding:

```math
∂Y_i/∂X_j = 0
```

for all:

```math
i ≠ j
```

This prevents cross-tenant contamination during batched execution.

---

### 3. Spectral-Gated Stability

A bounded spectral gate constrains update magnitude:

```math
||ΔW||_F ≤ ||W_proj||_F
```

ensuring stable behavior under severe Out-of-Distribution (OOD) shifts.

---

### 4. Quantization-Compatible Adaptation

Unlike conventional TTT, P-VTP executes natively alongside:

* NF4 quantization
* INT4 quantization
* QLoRA deployments

without requiring activation graph storage.

---

## Mathematical Formulation

### Variance as an Information Bottleneck

Temporal sequence variance is used as the adaptation signal:

```math
μ(X)=Var(X)
```

Motivation arises from the geometry of the empirical Fisher Information Matrix (FIM).

Under local isotropic assumptions:

```math
diag(F)
∝
E[X²]-(E[X])²
```

Variance provides a compact approximation of adaptation-relevant curvature information while maintaining:

```math
O(D)
```

memory complexity.

---

### Dynamic Low-Rank Update Generation

The Meta-Synthesizer generates:

```math
W_A ∈ R^{D×R}
```

and

```math
W_B ∈ R^{R×D}
```

such that:

```math
ΔW = W_AW_B
```

The final adapted output becomes:

```math
Y = XW_static + XΔW
```

---

## Benchmark Highlights

| Metric                | Result         |
| --------------------- | -------------- |
| Model                 | Qwen1.5-7B NF4 |
| GPU                   | NVIDIA T4      |
| Peak VRAM             | 12.89 GB       |
| Context Scaling       | 128K+          |
| OOD Stability Bound   | 32.33          |
| Hypernetwork OOD Norm | 29,945.75      |
| Pareto Optimal Rank   | 16             |

---

## Experimental Results

### Memory Scaling

| Context Length | Standard TTT | P-VTP   |
| -------------- | ------------ | ------- |
| 8K             | 6.50 GB      | 2.62 GB |
| 32K            | 24.50 GB     | 2.62 GB |
| 64K            | OOM (>80GB)  | 2.62 GB |
| 128K           | OOM (>80GB)  | 2.62 GB |

---

### Rank Ablation

| Rank | Parameters | Latency    |
| ---- | ---------- | ---------- |
| 4    | 32,768     | 196.36 ms  |
| 8    | 65,536     | 162.95 ms  |
| 16   | 131,072    | 238.94 ms  |
| 32   | 262,144    | 442.91 ms  |
| 128  | 1,048,576  | 2501.56 ms |

Rank 16 provides the best tradeoff between adaptation capacity and execution cost.

---

### OOD Stability

| Shift Type         | Hypernetwork | P-VTP |
| ------------------ | ------------ | ----- |
| In Distribution    | 12.45        | 12.18 |
| Code Domain        | 485.12       | 26.44 |
| Adversarial Domain | 29,945.75    | 32.33 |

The spectral gate prevents norm explosion under severe covariate shifts.

---

## Repository Structure

```text
P-VTP-Inference/

├── README.md
├── LICENSE
├── CITATION.cff
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── requirements.txt
├── environment.yml
│
├── paper/
│   ├── pvtp_preprint.pdf
│   └── supplementary.pdf
│
├── docs/
│   ├── architecture.md
│   ├── theory.md
│   ├── benchmarks.md
│   └── limitations.md
│
├── assets/
│   ├── architecture.png
│   ├── memory_scaling.png
│   ├── rank_ablation.png
│   └── ood_stability.png
│
├── src/
│   ├── synthesizer/
│   ├── paging/
│   └── isolation/
│
├── experiments/
│   ├── memory/
│   ├── rank_ablation/
│   └── ood/
│
├── results/
│   ├── logs/
│   └── figures/
│
└── tests/
```

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/P-VTP-Inference.git

cd P-VTP-Inference

pip install -r requirements.txt
```

---

## Reproducing Results

### Memory Scaling

```bash
python experiments/memory/run_memory_test.py
```

Expected:

```text
Peak VRAM ≈ 12.89 GB
```

---

### Rank Ablation

```bash
python experiments/rank_ablation/run_latency_test.py
```

Expected:

```text
Rank-16 Pareto Boundary
Latency ≈ 238.94 ms
```

---

### OOD Stability

```bash
python experiments/ood/run_stability_test.py
```

Expected:

```text
Bounded Norm Ceiling ≈ 32.33
```

---

## Current Limitations

* Large-scale adaptation-quality evaluation is ongoing.
* LongBench, RULER, GSM8K, and MMLU benchmarks have not yet been completed.
* Full 1B-token distillation remains pending compute allocation.
* Cross-architecture transfer is unsupported.
* P-VTP currently operates as an architecture-specific adaptation layer.

---

## Roadmap

### Completed

* [x] Meta-Synthesizer implementation
* [x] Spectral Gate
* [x] Quantized Qwen integration
* [x] Memory profiling
* [x] OOD stability benchmarking
* [x] Rank ablation studies

### In Progress

* [ ] 1B-token distillation
* [ ] LongBench evaluation
* [ ] RULER evaluation
* [ ] GSM8K evaluation
* [ ] MMLU evaluation

### Future

* [ ] Multi-GPU deployment
* [ ] Tensor Parallel integration
* [ ] Large-scale serving benchmarks
* [ ] Conference submission

---

## Citation

```bibtex
@software{pvtp2026,
  author = {Gurleen Kaur Bedi},
  title = {Predictive Virtual Tensor Paging (P-VTP)},
  year = {2026},
  url = {https://github.com/YOUR_USERNAME/P-VTP-Inference}
}
```

---

## License

This project is released under the MIT License.

See the LICENSE file for details.
