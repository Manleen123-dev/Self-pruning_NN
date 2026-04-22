"""
Self-Pruning Neural Network - Standalone Implementation

This script contains the PrunableLinear module, the model definition, 
and the complete training/evaluation loop to satisfy the single-script requirement.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np


# ==========================================
# 1. Prunable Layer Definition
# ==========================================
class PrunableLinear(nn.Module):
    """Linear layer with learnable sigmoid gates for soft pruning."""
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        
        # Unconstrained gate scores, which will be pushed through a sigmoid
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        # Initialize weights
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # Initialize gates slightly positive (sigmoid(2.0) ≈ 0.88) so weights 
        # start mostly active, allowing the network to train before pruning
        nn.init.constant_(self.gate_scores, 2.0)
        
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with on-the-fly soft pruning."""
        # Smooth, differentiable mapping of scores to [0, 1]
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return detached gate probabilities for analysis."""
        return torch.sigmoid(self.gate_scores).detach()


# ==========================================
# 2. Network Definition
# ==========================================
class SelfPruningNet(nn.Module):
    """Fully connected CIFAR-10 classifier using PrunableLinear layers."""
    
    def __init__(self, hidden_sizes=[1024, 512, 256]):
        super().__init__()
        layers = []
        prev_size = 3 * 32 * 32  # CIFAR-10 flattened input
        
        # Build hidden layers dynamically
        for hidden_size in hidden_sizes:
            layers.append(PrunableLinear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(0.3))
            prev_size = hidden_size

        # Final classification layer
        layers.append(PrunableLinear(prev_size, 10))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        return self.network(x)

    def get_sparsity(self, threshold: float = 0.01) -> float:
        """Calculate the percentage of globally pruned weights."""
        total, pruned = 0, 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = module.get_gates()
                total += gates.numel()
                pruned += (gates < threshold).sum().item()
        return (pruned / total * 100.0) if total > 0 else 0.0


# ==========================================
# 3. Loss & Regularization
# ==========================================
def compute_total_loss(logits, targets, model, lambda_sparse):
    """Compute Cross Entropy combined with L1 sparsity loss on the gates."""
    ce_loss = F.cross_entropy(logits, targets)
    
    # L1 penalty on the sigmoid gates
    sparse_loss = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            sparse_loss = sparse_loss + gates.sum()
            
    return ce_loss + (lambda_sparse * sparse_loss)


# ==========================================
# 4. Plotting Utility
# ==========================================
def plot_gate_distribution(model, filename="gate_distribution.png"):
    """Plots the distribution of gate values to visualize pruning behavior."""
    gates_list = []
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates_list.append(module.get_gates().cpu().flatten().numpy())
            
    all_gates = np.concatenate(gates_list)
    
    plt.figure(figsize=(8, 5))
    plt.hist(all_gates, bins=50, range=(0.0, 1.0), color="steelblue", alpha=0.8, log=True)
    plt.title("Gate Value Distribution (Soft Pruning)")
    plt.xlabel("Gate Value (sigmoid output)")
    plt.ylabel("Frequency (Log Scale)")
    plt.axvline(x=0.01, color="red", linestyle="--", label="Prune threshold (0.01)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Gate distribution plot saved to '{filename}'.")


# ==========================================
# 5. Training & Evaluation Loop
# ==========================================
def main():
    # Configuration
    BATCH_SIZE = 128
    EPOCHS = 10
    LR = 1e-3
    LAMBDA_SPARSE = 0.02  # Tunable hyperparameter
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Starting Training on {DEVICE} | Lambda: {LAMBDA_SPARSE}")

    # Data Loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Model & Optimizer
    model = SelfPruningNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # Training Loop
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(inputs)
            loss = compute_total_loss(logits, targets, model, LAMBDA_SPARSE)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(1) == targets).sum().item()
            total += targets.size(0)
            
        train_acc = 100.0 * correct / total
        
        # Evaluation Loop
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                logits = model(inputs)
                val_correct += (logits.argmax(1) == targets).sum().item()
                val_total += targets.size(0)
                
        val_acc = 100.0 * val_correct / val_total
        sparsity = model.get_sparsity()
        
        print(f"Epoch [{epoch}/{EPOCHS}] | Loss: {total_loss/total:.4f} | "
              f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Sparsity: {sparsity:.1f}%")

    # Generate Final Plot
    plot_gate_distribution(model, "final_gate_distribution.png")
    print("Training Complete!")

if __name__ == "__main__":
    main()