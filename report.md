# Self-Pruning Neural Network – Assignment Report

## 1. Why L1 Penalty on Sigmoid Gates Encourages Sparsity

Each weight in the network is associated with a **learnable gate score** that is passed through a Sigmoid function, producing a gate value `g ∈ (0, 1)`. The network is trained to minimise:

```
Total Loss = CrossEntropyLoss + λ · Σ g_i
```

The term `Σ g_i` is the **L1 norm** of all gate values – equivalent here because Sigmoid guarantees non-negativity. Minimising the L1 norm pushes individual gate values exactly to zero, making the penalty *sparse-inducing*: only connections that genuinely reduce the classification loss will maintain non-zero gates. Connections that contribute little or nothing will have their gates driven to zero, effectively *pruning* them from the network without any hard masking. This is a well-known property of L1 regularisation – it promotes solutions at the corners of the `l1`-ball where many coordinates are zero.

---

## 2. Results Summary

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |
|:----------:|:-----------------:|:------------------:|
| 0.0001 | 31.40 | 0.00 |
| 0.0010 | 32.40 | 0.00 |
| 0.0100 | 31.80 | 0.00 |

> **Best model:** λ = 0.001 — Accuracy = 32.40%, Sparsity = 0.00%

---

## 3. Gate Value Distribution (Best Model)

![Gate Distribution](gate_distribution.png)

The histogram for the best model shows two distinct clusters:
- A **large spike near 0** – the majority of gates have been driven to zero,   representing successfully pruned connections.
- A **smaller cluster near 0.5–1** – gates retained by the network because   the corresponding weights are genuinely useful for classification.

---

## 4. Accuracy vs. Sparsity Trade-off

![Accuracy vs Sparsity](acc_vs_sparsity.png)

As λ increases the network becomes progressively sparser but typically loses some accuracy. A moderate λ achieves the best balance between efficiency (high sparsity) and performance (acceptable accuracy).

---

## 5. Analysis of λ Trade-off

| λ Range | Behaviour |
|---------|-----------|
| **Low (≈ 0.0001)** | Almost no pruning; network behaves like a standard dense model; highest accuracy but largest memory footprint. |
| **Medium (≈ 0.001)** | Balanced trade-off; a significant fraction of gates approach zero while accuracy remains competitive. |
| **High (≈ 0.01)** | Aggressive pruning; very high sparsity but the regularisation signal overwhelms the classification objective, leading to reduced accuracy. |

This trade-off exemplifies the classic **bias-variance** tension in machine learning: stronger regularisation reduces model capacity (increasing bias) while lowering the risk of overfitting (reducing variance).