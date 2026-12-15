"""Scores of predictions against the truth. Plain functions of tensors, shared by the training
module (validation logging) and the evaluation scripts, so every number has one definition.

Training losses stay in the module (src/train/); metrics live here.
"""

import torch


def regression_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
    """mse, rmse and relative L2 error (||prediction - target|| / ||target||, whole batch)."""
    squared_error = (predictions - targets) ** 2
    mean_squared_error = squared_error.mean()
    relative_l2_error = squared_error.sum().sqrt() / targets.pow(2).sum().sqrt()
    return {
        "mse": mean_squared_error,
        "rmse": mean_squared_error.sqrt(),
        "relative_l2": relative_l2_error,
    }
