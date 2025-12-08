import torch
import torch.nn as nn
import torch.nn.functional as F

class RaDeL(nn.Module):
    def __init__(self, lambda_reg: float = 1.0):
        super().__init__()
        self.lambda_reg = lambda_reg

    def forward(
        self,
        y_pred: torch.Tensor, y_true: torch.Tensor,
        yT_pred: torch.Tensor, T_true: torch.Tensor,
        yS_pred: torch.Tensor, S_true: torch.Tensor
    ) -> torch.Tensor:
        # Horizon-decay weights l^{-1/2}
        L = y_pred.size(1)
        weights = torch.arange(1, L + 1,
                               dtype=y_pred.dtype,
                               device=y_pred.device).pow(-0.5)  # [L]
        w = weights.view(1, L, 1)  # broadcast to [B, L, C]

        # Branch errors
        eT = yT_pred - T_true  # [B,L,C]
        eS = yS_pred - S_true

        # 1. Decayed Individual Branch Loss (L_branches)
        # Sum of horizon-weighted MAEs for each branch
        loss_branches = (w * (eT.abs() + eS.abs())).mean()

        # 2. Decayed Interaction Penalty (L_interaction)
        # Horizon-weighted squared error of the sum of branch errors
        interaction_term = (eT + eS).pow(2)
        loss_interaction = (w * interaction_term).mean()

        # Total Loss
        return loss_branches + self.lambda_reg * loss_interaction 