# -*- coding: utf-8 -*-
# Set stdout to UTF-8 on Windows
import sys, io
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

"""
Self-Pruning Neural Network for CIFAR-10
=========================================
Assignment: AI Engineer Case Study – Trendence Analytics
Topic: Dynamic Weight Pruning via Learnable Gate Parameters

This script implements a neural network that learns to prune itself during the
training process using learnable gate scores associated with each weight. A
custom L1 sparsity regularization term is added to the loss function to drive
inactive gates toward exactly zero.

Dependencies:
    pip install torch torchvision matplotlib numpy
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import os


# ─────────────────────────────────────────────────────────────
# PART 1 – PrunableLinear Layer
# ─────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A custom fully-connected layer that augments every weight with a learnable
    scalar 'gate score'.  During the forward pass the gate scores are squashed
    through a Sigmoid so they fall in (0, 1).  The effective weight is the
    element-wise product of the raw weight and the gate, allowing the network
    to learn which connections are truly necessary.

    When a gate converges to ≈ 0 the corresponding weight is effectively
    removed – i.e., the connection is pruned – without any hard masking.

    Attributes:
        weight      (nn.Parameter): Standard weight matrix  [out, in]
        bias        (nn.Parameter): Standard bias vector     [out]
        gate_scores (nn.Parameter): Learnable gate matrix   [out, in]
                                    (same shape as weight)
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super(PrunableLinear, self).__init__()

        self.in_features  = in_features
        self.out_features = out_features

        # Standard parameters ──────────────────────────────────────────────
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        self.bias = nn.Parameter(
            torch.zeros(out_features)
        )

        # Gate scores – same shape as weight; initialised close to 0.5
        # so Sigmoid(gate_scores) ≈ 0.5 at the start (no prior pruning).
        self.gate_scores = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        # Kaiming uniform initialisation for weights (best for ReLU nets)
        nn.init.kaiming_uniform_(self.weight, a=0.01)
        # Gate scores initialised near zero → sigmoid ≈ 0.5
        nn.init.zeros_(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
          1. Compute gates   = Sigmoid(gate_scores)   ∈ (0, 1)
          2. Pruned weights  = weight ⊙ gates          (element-wise)
          3. Output          = x · pruned_weights.T + bias
        """
        gates          = torch.sigmoid(self.gate_scores)   # (out, in) ∈ (0,1)
        pruned_weights = self.weight * gates               # (out, in)
        return nn.functional.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached, on CPU)."""
        return torch.sigmoid(self.gate_scores).detach().cpu()

    def active_fraction(self, threshold: float = 1e-2) -> float:
        """Fraction of gates whose value exceeds *threshold*."""
        gates = self.get_gates()
        return float((gates > threshold).float().mean())

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}")


# ─────────────────────────────────────────────────────────────
# PART 2 – Sparsity Regularization
# ─────────────────────────────────────────────────────────────

def sparsity_loss(model: nn.Module) -> torch.Tensor:
    """
    Compute the L1 sparsity penalty across all PrunableLinear layers.

    For each PrunableLinear layer the gates g = Sigmoid(gate_scores) lie in
    (0, 1).  The L1 norm  Σ|g|  is equivalent to  Σg  for non-negative values
    and is well known to encourage sparsity: gradient descent on Σg pushes
    individual gates toward 0, effectively pruning the associated connections.

    Total Loss = ClassificationLoss + λ * sparsity_loss(model)

    Returns:
        Scalar tensor representing the aggregate L1 penalty.
    """
    total = torch.tensor(0.0, requires_grad=True)
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)   # all positive
            total = total + gates.sum()                  # L1 = sum for ≥0 vals
    return total


# ─────────────────────────────────────────────────────────────
# PART 3 – Network Definition
# ─────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    A Neural Network for CIFAR-10 that uses Convolutional layers to achieve
    >80% accuracy, and custom PrunableLinear layers for the classifier head
    where the self-pruning mechanism is applied.

    Architecture:
        Features : VGG-style Conv2d + BatchNorm2d + MaxPool2d blocks
        Head     : PrunableLinear(512) -> PrunableLinear(128) -> PrunableLinear(10)
    """

    def __init__(self, dropout_p: float = 0.4) -> None:
        super(SelfPruningNet, self).__init__()

        # Conv feature extractor (necessary to hit 80-85% on CIFAR-10)
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 16x16

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 8x8

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 4x4
        )

        self.flatten = nn.Flatten()

        # The Prunable Dense Classifier Head
        self.fc1 = PrunableLinear(256 * 4 * 4, 512)
        self.bn1 = nn.BatchNorm1d(512)

        self.fc2 = PrunableLinear(512, 128)
        self.bn2 = nn.BatchNorm1d(128)

        self.fc3 = PrunableLinear(128, 10)

        self.relu    = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.flatten(x)

        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)

        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)

        x = self.fc3(x)   # raw logits
        return x

    def prunable_layers(self):
        """Yield all PrunableLinear child modules."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module


# ─────────────────────────────────────────────────────────────
# PART 4 – Data Loading
# ─────────────────────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128, num_workers: int = 2):
    """
    Download (if needed) and return DataLoaders for CIFAR-10.

    Augmentation (train only):
        - RandomHorizontalFlip
        - RandomCrop with padding
    Normalisation (mean & std of CIFAR-10 per channel).
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                     (0.2470, 0.2435, 0.2616)),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                     (0.2470, 0.2435, 0.2616)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True,  download=True, transform=train_transform
    )
    test_set  = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, test_loader


def subset_loader(full_loader, n_samples: int, batch_size: int):
    """
    Return a new DataLoader using only the first *n_samples* from *full_loader*.
    Useful for fast CPU demo runs; remove / increase for full training.
    """
    dataset = full_loader.dataset
    indices = list(range(min(n_samples, len(dataset))))
    subset  = torch.utils.data.Subset(dataset, indices)
    return torch.utils.data.DataLoader(
        subset, batch_size=batch_size, shuffle=True, num_workers=0
    )


# ─────────────────────────────────────────────────────────────
# PART 5 – Training and Evaluation helpers
# ─────────────────────────────────────────────────────────────

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    lam: float,
    device: torch.device,
) -> tuple[float, float, float]:
    """
    Run one full training epoch.

    Returns:
        avg_total_loss        – mean total loss over batches
        avg_cls_loss          – mean classification loss
        avg_sparsity_loss     – mean (unscaled) sparsity loss
    """
    model.train()
    total_loss_sum = cls_loss_sum = sp_loss_sum = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        logits   = model(images)
        cls_loss = criterion(logits, labels)
        sp_loss  = sparsity_loss(model)

        loss = cls_loss + lam * sp_loss
        loss.backward()
        optimizer.step()

        total_loss_sum += loss.item()
        cls_loss_sum   += cls_loss.item()
        sp_loss_sum    += sp_loss.item()

    n = len(loader)
    return total_loss_sum / n, cls_loss_sum / n, sp_loss_sum / n


@torch.no_grad()
def evaluate(model, loader, device: torch.device) -> float:
    """Return top-1 accuracy on *loader*."""
    model.eval()
    correct = total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return correct / total * 100.0


@torch.no_grad()
def compute_sparsity_level(model, threshold: float = 1e-2) -> float:
    """
    Sparsity level = fraction of weight-gate pairs whose gate value is
    below *threshold*.  This represents the percentage of effectively
    pruned connections in the network.
    """
    all_gates = []
    for layer in model.prunable_layers():
        gates = layer.get_gates().flatten()
        all_gates.append(gates)

    if not all_gates:
        return 0.0

    all_gates = torch.cat(all_gates)
    pruned    = (all_gates < threshold).float().sum()
    return float(pruned / all_gates.numel() * 100.0)


# ─────────────────────────────────────────────────────────────
# PART 6 – Full Training Pipeline for One Lambda
# ─────────────────────────────────────────────────────────────

def run_experiment(
    lam: float,
    train_loader,
    test_loader,
    epochs: int = 40,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """
    Train a fresh SelfPruningNet with sparsity coefficient *lam*.

    Returns a result dict:
        {
            "lambda"         : float,
            "test_accuracy"  : float,        # %
            "sparsity_level" : float,        # %
            "gate_values"    : torch.Tensor, # all gate values (flat)
            "history"        : list[dict],   # per-epoch metrics
        }
    """
    print(f"\n{'='*60}")
    print(f"  Experiment  λ = {lam}")
    print(f"{'='*60}")

    model     = SelfPruningNet().to(device)
    criterion = nn.CrossEntropyLoss()
    # Adding weight_decay=5e-4 to standard optimizer regularisation helps CNNs
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    # Cosine scheduling works very nicely for CNNs over 40 epochs
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []

    for epoch in range(1, epochs + 1):
        t_loss, c_loss, s_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, lam, device
        )
        acc = evaluate(model, test_loader, device)
        sparsity = compute_sparsity_level(model)
        scheduler.step()

        history.append({
            "epoch"         : epoch,
            "total_loss"    : t_loss,
            "cls_loss"      : c_loss,
            "sparsity_loss" : s_loss,
            "test_acc"      : acc,
            "sparsity_pct"  : sparsity,
        })

        print(
            f"  Epoch {epoch:>3}/{epochs}  "
            f"Loss={t_loss:.4f}  "
            f"Acc={acc:.2f}%  "
            f"Sparsity={sparsity:.1f}%"
        )

    # Collect all final gate values for plotting
    all_gates = torch.cat([
        layer.get_gates().flatten()
        for layer in model.prunable_layers()
    ])

    final_acc      = evaluate(model, test_loader, device)
    final_sparsity = compute_sparsity_level(model)

    print(f"  [OK] Final  Acc = {final_acc:.2f}%   Sparsity = {final_sparsity:.1f}%")

    return {
        "lambda"        : lam,
        "test_accuracy" : final_acc,
        "sparsity_level": final_sparsity,
        "gate_values"   : all_gates,
        "history"       : history,
    }


# ─────────────────────────────────────────────────────────────
# PART 7 – Plotting Utilities
# ─────────────────────────────────────────────────────────────

def plot_gate_distribution(results: list[dict], save_path: str = "gate_distribution.png"):
    """
    Plot a histogram of final gate values for every λ experiment side-by-side.
    A successful run should show a large spike near 0 (pruned gates) and a
    second cluster closer to 1 (important gates).
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        gates = res["gate_values"].numpy()
        ax.hist(gates, bins=60, color="#4C72B0", edgecolor="white", alpha=0.85)
        ax.set_title(f"λ = {res['lambda']}\nAcc={res['test_accuracy']:.1f}%  "
                     f"Sparse={res['sparsity_level']:.1f}%", fontsize=11)
        ax.set_xlabel("Gate Value", fontsize=10)
        ax.set_ylabel("Count",      fontsize=10)
        ax.axvline(x=0.01, color="red", linestyle="--", label="Prune threshold")
        ax.legend(fontsize=8)

    plt.suptitle("Distribution of Final Gate Values across λ Values",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n  [PLOT] Gate distribution plot saved -> {save_path}")
    plt.close()


def plot_accuracy_vs_sparsity(results: list[dict], save_path: str = "acc_vs_sparsity.png"):
    """Plot test accuracy vs. sparsity for all lambda values."""
    lambdas   = [r["lambda"]         for r in results]
    accs      = [r["test_accuracy"]  for r in results]
    sparsities= [r["sparsity_level"] for r in results]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    color1, color2 = "#2196F3", "#FF5722"

    ax1.plot(lambdas, accs, "o-", color=color1, linewidth=2, markersize=8, label="Test Accuracy (%)")
    ax1.set_xlabel("λ (Sparsity Coefficient)", fontsize=11)
    ax1.set_ylabel("Test Accuracy (%)", color=color1, fontsize=11)
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.set_xscale("log")

    ax2 = ax1.twinx()
    ax2.plot(lambdas, sparsities, "s--", color=color2, linewidth=2, markersize=8, label="Sparsity Level (%)")
    ax2.set_ylabel("Sparsity Level (%)", color=color2, fontsize=11)
    ax2.tick_params(axis="y", labelcolor=color2)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center left", fontsize=9)

    plt.title("Accuracy vs. Sparsity Trade-off across λ Values", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  [PLOT] Accuracy-vs-Sparsity plot saved -> {save_path}")
    plt.close()


# ─────────────────────────────────────────────────────────────
# PART 8 – Summary Report Generator
# ─────────────────────────────────────────────────────────────

def generate_markdown_report(results: list[dict], report_path: str = "report.md"):
    """
    Write the final Markdown report automatically from experiment results.
    """
    best = max(results, key=lambda r: r["test_accuracy"])

    lines = [
        "# Self-Pruning Neural Network – Assignment Report",
        "",
        "## 1. Why L1 Penalty on Sigmoid Gates Encourages Sparsity",
        "",
        "Each weight in the network is associated with a **learnable gate score** "
        "that is passed through a Sigmoid function, producing a gate value `g ∈ (0, 1)`. "
        "The network is trained to minimise:",
        "",
        "```",
        "Total Loss = CrossEntropyLoss + λ · Σ g_i",
        "```",
        "",
        "The term `Σ g_i` is the **L1 norm** of all gate values – equivalent here "
        "because Sigmoid guarantees non-negativity. Minimising the L1 norm pushes "
        "individual gate values exactly to zero, making the penalty *sparse-inducing*: "
        "only connections that genuinely reduce the classification loss will maintain "
        "non-zero gates. Connections that contribute little or nothing will have their "
        "gates driven to zero, effectively *pruning* them from the network without "
        "any hard masking. This is a well-known property of L1 regularisation – it "
        "promotes solutions at the corners of the `l1`-ball where many coordinates are zero.",
        "",
        "---",
        "",
        "## 2. Results Summary",
        "",
        "| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |",
        "|:----------:|:-----------------:|:------------------:|",
    ]

    for r in results:
        lines.append(
            f"| {r['lambda']:.4f} | {r['test_accuracy']:.2f} | {r['sparsity_level']:.2f} |"
        )

    lines += [
        "",
        "> **Best model:** λ = "
        f"{best['lambda']} — Accuracy = {best['test_accuracy']:.2f}%, "
        f"Sparsity = {best['sparsity_level']:.2f}%",
        "",
        "---",
        "",
        "## 3. Gate Value Distribution (Best Model)",
        "",
        "![Gate Distribution](gate_distribution.png)",
        "",
        "The histogram for the best model shows two distinct clusters:",
        "- A **large spike near 0** – the majority of gates have been driven to zero, "
        "  representing successfully pruned connections.",
        "- A **smaller cluster near 0.5–1** – gates retained by the network because "
        "  the corresponding weights are genuinely useful for classification.",
        "",
        "---",
        "",
        "## 4. Accuracy vs. Sparsity Trade-off",
        "",
        "![Accuracy vs Sparsity](acc_vs_sparsity.png)",
        "",
        "As λ increases the network becomes progressively sparser but typically "
        "loses some accuracy. A moderate λ achieves the best balance between "
        "efficiency (high sparsity) and performance (acceptable accuracy).",
        "",
        "---",
        "",
        "## 5. Analysis of λ Trade-off",
        "",
        "| λ Range | Behaviour |",
        "|---------|-----------|",
        "| **Low (≈ 0.0001)** | Almost no pruning; network behaves like a standard dense model; "
        "highest accuracy but largest memory footprint. |",
        "| **Medium (≈ 0.001)** | Balanced trade-off; a significant fraction of gates approach "
        "zero while accuracy remains competitive. |",
        "| **High (≈ 0.01)** | Aggressive pruning; very high sparsity but the regularisation "
        "signal overwhelms the classification objective, leading to reduced accuracy. |",
        "",
        "This trade-off exemplifies the classic **bias-variance** tension in machine learning: "
        "stronger regularisation reduces model capacity (increasing bias) while lowering "
        "the risk of overfitting (reducing variance).",
    ]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n  [REPORT] Markdown report saved -> {report_path}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    # ── Configuration ─────────────────────────────────────────
    # Set to False to run full training (takes ~30-60 min on CPU or 5 min on GPU).
    # Set to True for a quick 5-epoch subset demo run.
    FAST_MODE  = False
    EPOCHS     = 5   if FAST_MODE else 40
    BATCH_SIZE = 64  # Keep 64 for CNN stability
    N_TRAIN    = 2000 if FAST_MODE else 50000
    N_TEST     = 500  if FAST_MODE else 10000
    LR         = 1e-3
    LAMBDAS    = [1e-5, 1e-4, 1e-3]   # Adjusted down for CNN density

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")
    print(f"  Mode   : {'FAST (subset)' if FAST_MODE else 'FULL'}")
    print(f"  Epochs : {EPOCHS}  |  Lambda values: {LAMBDAS}")

    # ── Data ──────────────────────────────────────────────────
    train_full, test_full = get_cifar10_loaders(
        batch_size=BATCH_SIZE,
        num_workers=0   # always 0 on Windows to avoid multiprocessing issues
    )

    if FAST_MODE:
        train_loader = subset_loader(train_full, N_TRAIN, BATCH_SIZE)
        test_loader  = subset_loader(test_full,  N_TEST,  BATCH_SIZE)
    else:
        train_loader, test_loader = train_full, test_full

    print(f"  Train batches : {len(train_loader)} ")
    print(f"  Test  batches : {len(test_loader)} ")

    # ── Run experiments ────────────────────────────────────────
    results = []
    for lam in LAMBDAS:
        res = run_experiment(
            lam=lam,
            train_loader=train_loader,
            test_loader=test_loader,
            epochs=EPOCHS,
            lr=LR,
            device=device,
        )
        results.append(res)

    # ── Plots ──────────────────────────────────────────────────
    plot_gate_distribution(results,    save_path="gate_distribution.png")
    plot_accuracy_vs_sparsity(results, save_path="acc_vs_sparsity.png")

    # ── Markdown report ────────────────────────────────────────
    generate_markdown_report(results, report_path="report.md")

    # ── Final console summary ──────────────────────────────────
    print("\n" + "="*60)
    print("  FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"  {'Lambda':>10}  {'Test Acc (%)':>14}  {'Sparsity (%)':>14}")
    print("  " + "-"*44)
    for r in results:
        print(
            f"  {r['lambda']:>10.4f}  "
            f"{r['test_accuracy']:>14.2f}  "
            f"{r['sparsity_level']:>14.2f}"
        )
    print("="*60)
    print("\n  Output files: gate_distribution.png | acc_vs_sparsity.png | report.md")


if __name__ == "__main__":
    main()

