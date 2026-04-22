# Self-Pruning Neural Network Report

## 1. Method Overview

The self-pruning network augments every linear weight with a learnable gate. Instead of deciding up front which parameters survive, the model learns a real-valued `gate_scores` tensor with the same shape as each weight matrix. During the forward pass, every score is pushed through a sigmoid so the corresponding gate stays between 0 and 1. That gate is then multiplied element-wise with the raw weight. Gates near 1 keep a connection active, while gates near 0 suppress it.

The sigmoid is useful because it gives a smooth, differentiable mapping from unconstrained scores to interpretable gate values. This lets standard gradient descent update both the base weights and the gate parameters together. Early in training the gates start at `sigmoid(0) = 0.5`, which is intentionally neutral: every connection is partially active, and the optimizer can decide which ones should stay important.

The total objective combines classification accuracy with sparsity pressure:

```text
Total Loss = CrossEntropyLoss + lambda_sparse * SparsityLoss
```

`CrossEntropyLoss` pushes the network to predict the correct CIFAR-10 class, while `SparsityLoss` sums the gate values across all prunable layers. A higher `lambda_sparse` makes gate suppression more attractive, encouraging the model to discover a smaller effective subnet inside the larger dense architecture.

This creates a soft pruning mechanism during training. Unlike hard thresholding, no weight is abruptly deleted while gradients are still being computed. Instead, the model learns a continuous confidence score for each connection, and those gate values can later be analyzed or thresholded to obtain a sparse network.

## 2. Why L1 Encourages Sparsity

L1 regularization is especially effective for sparsity because its gradient behavior near zero differs sharply from L2 regularization. For a scalar parameter `w`, the derivative of `|w|` is constant in magnitude away from zero: the optimization signal does not fade simply because `w` has already become small. By contrast, the derivative of `w^2` is proportional to `w`, so the closer a parameter gets to zero, the weaker the shrinking force becomes.

That difference matters in pruning. If we want many learned gates to collapse toward zero, we need a penalty that continues applying pressure even after a gate has already started shrinking. L1 does exactly that: it keeps nudging small values downward with essentially the same intensity. L2 tends to smooth and shrink parameters, but it often leaves them as small nonzero values rather than truly sparse solutions.

This behavior is the same intuition behind Lasso regression. In the Lasso literature, an L1 penalty is known to produce sparse coefficient vectors because the optimization geometry favors solutions that land exactly on coordinate axes. In practical terms, that means some coefficients become zero and effectively drop out of the model. Here, the same principle is transferred from regression coefficients to neural gating variables.

In this project the penalized quantities are not the raw gate scores themselves, but `sigmoid(gate_scores)`. That design matters. The raw scores remain unconstrained and easy to optimize, while the sigmoid converts them into bounded gate values that are easy to interpret as "how active is this connection?" Applying L1 to the sigmoid outputs means the model is directly penalized for keeping too many gates open.

Together, sigmoid plus L1 yields a soft, differentiable pruning pipeline. The sigmoid makes the gating mask continuous and trainable; the L1 term keeps applying pressure on low-importance gates; and the supervised classification loss resists pruning connections that are necessary for accuracy. The resulting model learns a tradeoff between expressive capacity and compactness instead of relying on a post-hoc pruning heuristic alone.

## 3. Results Table

Populate this table after running:

```bash
python scripts/train.py --run_all_lambdas --epochs 50
python scripts/evaluate.py --checkpoint results/lambda_1e-4/best_model.pt --compare_all --results_dir results
```

| lambda | Test Accuracy (%) | Sparsity Level (%) | Notes |
| --- | ---: | ---: | --- |
| 1e-5 (Low) | TBD after full run | TBD after full run | Baseline, minimal pruning |
| 1e-4 (Medium) | TBD after full run | TBD after full run | Balanced tradeoff |
| 1e-3 (High) | TBD after full run | TBD after full run | Aggressive pruning |

## 4. Gate Distribution Plot

After training, the gate histogram is saved as `gate_distribution.png` inside each run directory. For the best model, include that figure here in the final submission:

```markdown
![Gate Distribution](../results/lambda_1e-4/gate_distribution.png)
```

A strongly bimodal distribution is the ideal qualitative signature. A spike near 0 indicates many gates were effectively pruned, while a separate cluster away from 0 indicates another subset of connections remained meaningfully active. That separation shows the optimizer did more than just shrink everything uniformly; it learned a genuine distinction between useful and unnecessary weights.

## 5. Tradeoff Analysis

The sparsity coefficient `lambda_sparse` controls the balance between predictive accuracy and model compactness. At very low values such as `1e-5`, the classification objective dominates, so the model has little incentive to switch off many connections. Accuracy is usually strongest in this regime, but sparsity gains tend to be modest.

At intermediate values such as `1e-4`, the model often reaches the most attractive operating point. The gate penalty is strong enough to suppress redundant weights, yet not so strong that the classifier collapses important features. This is typically where the best sparsity-accuracy tradeoff appears.

At high values such as `1e-3`, the optimizer may over-prune. Too many gates are pushed downward, and the network loses effective capacity before it has learned sufficiently rich decision boundaries. Accuracy falls because the pruning pressure is no longer acting as a useful regularizer; it becomes a bottleneck that removes genuinely informative connections.

The sweet spot is therefore the smallest model that preserves most of the baseline accuracy. In practice, that is the run where sparsity increases substantially relative to `1e-5`, but validation and test accuracy remain close to the best-performing configuration.

## 6. Potential Improvements

1. Apply hard thresholding after training to convert soft gate values into a truly sparse inference graph and measure the post-threshold accuracy drop.
2. Explore structured pruning by learning channel-level or neuron-level gates instead of individual weight gates, which is often more deployment-friendly.
3. Add iterative pruning and fine-tuning cycles so the model can recover accuracy after aggressive gate suppression.
4. Learn layer-specific sparsity coefficients or thresholds, since different layers often tolerate pruning at different rates.
5. Compare the learned-gate method against magnitude pruning and L0-style relaxations to better understand the tradeoffs in optimization stability and final sparsity.
