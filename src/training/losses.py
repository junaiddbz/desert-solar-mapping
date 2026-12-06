"""
src/training/losses.py
======================
Loss functions for binary segmentation.

Classes
-------
DiceLoss      – Soft Dice loss applied to logits.
BCELoss       – Binary cross-entropy loss (wraps nn.BCEWithLogitsLoss).
DiceBCELoss   – 0.5 × Dice + 0.5 × BCE combined loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Binary Soft Dice loss.

    Applies ``torch.sigmoid`` to raw logits internally, so ``logits`` should
    be **unnormalised** (pre-sigmoid) predictions.

    Parameters
    ----------
    smooth:
        Additive smoothing term for numerical stability.  Default: 1.0.
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Dice loss.

        Parameters
        ----------
        logits:
            Raw model outputs (pre-sigmoid), float tensor of any shape.
        targets:
            Binary ground-truth labels, same shape as ``logits``, float tensor.

        Returns
        -------
        torch.Tensor
            Scalar Dice loss.
        """
        # Force float32 reduction to prevent half-precision underflow/overflow under AMP autocast
        probs = torch.sigmoid(logits.float())
        probs_flat = probs.view(-1)
        targets_flat = targets.float().view(-1)

        intersection = (probs_flat * targets_flat).sum()
        dice_coef = (2.0 * intersection + self.smooth) / (
            probs_flat.sum() + targets_flat.sum() + self.smooth
        )
        return 1.0 - dice_coef


class BCELoss(nn.Module):
    """Binary cross-entropy loss wrapping ``nn.BCEWithLogitsLoss``.

    Accepts raw logits (no sigmoid needed from the caller).
    """

    def __init__(self) -> None:
        super().__init__()
        self._bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute BCE loss.

        Parameters
        ----------
        logits:
            Raw model outputs (pre-sigmoid), float tensor of any shape.
        targets:
            Binary ground-truth labels, same shape as ``logits``, float tensor.

        Returns
        -------
        torch.Tensor
            Scalar BCE loss.
        """
        return self._bce(logits, targets)


class DiceBCELoss(nn.Module):
    """Combined Dice + BCE loss.

    Computes ``dice_weight × DiceLoss + bce_weight × BCELoss``.
    Default weights are 0.5 / 0.5.

    Parameters
    ----------
    dice_weight:
        Weight applied to the Dice loss term.  Default: 0.5.
    bce_weight:
        Weight applied to the BCE loss term.  Default: 0.5.
    smooth:
        Smoothing term passed to :class:`DiceLoss`.  Default: 1.0.
    """

    def __init__(
        self,
        dice_weight: float = 0.5,
        bce_weight: float = 0.5,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self._dice = DiceLoss(smooth=smooth)
        self._bce = BCELoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute combined Dice + BCE loss.

        Parameters
        ----------
        logits:
            Raw model outputs (pre-sigmoid), float tensor of any shape.
        targets:
            Binary ground-truth labels, same shape as ``logits``, float tensor.

        Returns
        -------
        torch.Tensor
            Scalar combined loss: ``dice_weight * dice + bce_weight * bce``.
        """
        dice_loss = self._dice(logits, targets)
        bce_loss = self._bce(logits, targets)
        return self.dice_weight * dice_loss + self.bce_weight * bce_loss


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    batch, channels, h, w = 2, 1, 64, 64

    logits = torch.randn(batch, channels, h, w, dtype=torch.float32)
    targets = (torch.rand(batch, channels, h, w) > 0.5).float()

    criterion = DiceBCELoss()
    loss = criterion(logits, targets)

    assert loss.shape == torch.Size([]), f"Expected scalar, got shape {loss.shape}"
    print(f"DiceBCELoss value: {loss.item():.6f}")
    print("PASS")
