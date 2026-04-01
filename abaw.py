import os
import pickle
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TASK_EXPR = "expr"
TASK_VA = "va"
TASK_AU = "au"

EXPR_CLASSES = [
    "Neutral",
    "Anger",
    "Disgust",
    "Fear",
    "Happiness",
    "Sadness",
    "Surprise",
    "Other",
]
AU_CLASSES = [
    "AU1",
    "AU2",
    "AU4",
    "AU6",
    "AU7",
    "AU10",
    "AU12",
    "AU15",
    "AU23",
    "AU24",
    "AU25",
    "AU26",
]

TASK_DIRS = {
    TASK_EXPR: "EXPR_Recognition_Challenge",
    TASK_VA: "VA_Estimation_Challenge",
    TASK_AU: "AU_Detection_Challenge",
}

VIDEO_DIM = 1280
AUDIO_DIM = 768
DEFAULT_FPS = 30
STRIDE_SIZE = 50


def load_features(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def load_filtered(pickle_path, needed_videos: set, is_tuple=False):
    with open(pickle_path, "rb") as f:
        data = pickle.load(f)

    return {
        key: (val[0] if is_tuple else val)
        for key, val in data.items()
        if key.split("/")[0] in needed_videos
    }


def _strip_suffix(name: str) -> str:
    if name.endswith("_left"):
        return name[:-5]
    if name.endswith("_right"):
        return name[:-6]
    return name


def _parse_annotation(path: str, task: str) -> list:
    with open(path) as f:
        lines = f.read().splitlines()
    if task == TASK_EXPR:
        return [int(l) for l in lines[1:]]
    elif task == TASK_VA:
        return [tuple(float(x) for x in l.split(",")) for l in lines[1:]]
    elif task == TASK_AU:
        return [[int(x) for x in l.split(",")] for l in lines[1:]]


def _is_valid(label, task: str) -> bool:
    if task == TASK_EXPR:
        return label >= 0
    if task == TASK_VA:
        return label[0] >= -1.0 and label[1] >= -1.0
    if task == TASK_AU:
        return label[0] >= 0


class TCN(nn.Module):
    def __init__(
        self,
        num_classes=10,
        dropout=0.1,
        channels=None,
        kernels=None,
        btenck_koeffs=None,
        fc_dim=3072,
    ):
        super().__init__()
        channels = list(channels) if channels is not None else [1, 1024, 256, 128, 64]
        kernels = list(kernels) if kernels is not None else [3, 3, 5, 5, 7]
        btenck_koeffs = (
            list(btenck_koeffs) if btenck_koeffs is not None else [4, 4, 4, 4, 4]
        )
        layers = []
        channels[0] = fc_dim
        channels.append(num_classes)
        self.decoder = nn.ModuleList()
        self.residual_decoder = nn.ModuleList()
        self.residual_activations = nn.ModuleList()
        for i in range(len(channels) - 1):
            kernel_size = kernels[i]
            btneck_koeff = btenck_koeffs[i]
            btneck = channels[i] / btneck_koeff
            layers.append(
                nn.Conv1d(
                    in_channels=channels[i],
                    out_channels=channels[i] // btneck_koeff,
                    kernel_size=kernel_size,
                    padding=(kernel_size - 1) // 2,
                )
            )
            layers.append(nn.BatchNorm1d(num_features=channels[i] // btneck_koeff))
            layers.append(nn.Hardswish())
            layers.append(nn.Dropout(p=dropout))
            layers.append(
                nn.Conv1d(
                    in_channels=channels[i] // btneck_koeff,
                    out_channels=channels[(i + 1) % len(channels)],
                    kernel_size=1,
                    padding=0,
                )
            )
            layers.append(
                nn.BatchNorm1d(num_features=channels[(i + 1) % len(channels)])
            )
            if i < len(channels) - 1:
                layers.append(nn.Dropout(p=dropout))
            self.decoder.append(nn.Sequential(*layers))
            residual_obejcts = [
                nn.Conv1d(
                    in_channels=channels[i],
                    out_channels=channels[(i + 1) % len(channels)],
                    kernel_size=1,
                    padding=0,
                ),
                nn.BatchNorm1d(num_features=channels[(i + 1) % len(channels)]),
                nn.Hardswish(),
            ]
            self.residual_decoder.append(nn.Sequential(*residual_obejcts))
            self.residual_activations.append(nn.Hardswish())
            layers = []

    def forward(self, x):
        x = x.permute(0, 2, 1)
        for num_block, (decoder, residual_decoder) in enumerate(
            zip(self.decoder, self.residual_decoder)
        ):
            x = self.residual_activations[num_block](decoder(x) + residual_decoder(x))
        x = x.permute(0, 2, 1)
        return x


class GradNorm(nn.Module):
    def __init__(
        self,
        task_names: List[str],
        alpha: float = 1.5,
        lr: float = 1e-3,
    ):
        super().__init__()
        self.task_names = task_names
        self.task_idx = {n: i for i, n in enumerate(task_names)}
        self.alpha = alpha
        self.log_weights = nn.Parameter(torch.zeros(len(task_names)))
        self.optimizer = torch.optim.Adam([self.log_weights], lr=lr)
        self.initial_losses: Optional[Dict[str, float]] = None

    def init_losses(self, losses: Dict[str, torch.Tensor]):
        self.initial_losses = {
            n: losses[n].item()
            for n in self.task_names
            if n in losses and losses[n].item() > 1e-9
        }

    @property
    def weights(self) -> torch.Tensor:
        w = torch.exp(self.log_weights)
        return w * len(self.task_names) / w.sum()

    def weighted_loss(
        self, losses: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, dict]:
        weights = self.weights
        total = torch.tensor(0.0, device=self.log_weights.device)
        out = {}
        for name, loss in losses.items():
            if name in self.task_idx:
                w = weights[self.task_idx[name]]
                out[name] = w * loss
                total = total + out[name]
        return total, out

    def update_weights(
        self,
        losses: Dict[str, torch.Tensor],
        shared_param: torch.Tensor,
    ):
        if self.initial_losses is None:
            self.init_losses(losses)
            return

        weights = self.weights
        active = [n for n in self.task_names if n in losses]

        grad_norms = []
        for name in active:
            i = self.task_idx[name]
            gl = torch.autograd.grad(
                weights[i] * losses[name],
                shared_param,
                retain_graph=True,
                create_graph=True,  # True required
                allow_unused=True,
            )[0]
            gn = (
                gl.norm()
                if gl is not None
                else torch.tensor(0.0, device=self.log_weights.device)
            )
            grad_norms.append(gn)
            del gl

        grad_norms = torch.stack(grad_norms)

        mean_norm = grad_norms.mean().detach()
        loss_ratios = torch.stack(
            [
                losses[n].detach() / max(self.initial_losses.get(n, 1e-8), 1e-8)
                for n in active
            ]
        )
        r = loss_ratios / (loss_ratios.mean() + 1e-8)
        target_norms = (mean_norm * r**self.alpha).detach()

        gn_loss = F.l1_loss(grad_norms, target_norms)
        self.optimizer.zero_grad()
        gn_loss.backward()
        self.optimizer.step()

        with torch.no_grad():
            w = torch.exp(self.log_weights)
            norm = w.sum() / len(self.task_names)
            self.log_weights.copy_(torch.log(w / norm))


def compute_task_losses(
    batch: dict,
    features: torch.Tensor,
    heads,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    losses = {}
    label_mask = batch["label_mask"].to(features.device)

    out = heads(features)

    task_mask = batch["expr_mask"].to(features.device)
    if task_mask.any():
        pred = out["expr"][task_mask]  # (N, W, 8)
        lmask = label_mask[task_mask]  # (N, W)
        target = batch["label_expr"].to(features.device)[task_mask]  # (N, W)
        pred_flat = pred[lmask]  # (M, 8)
        target_flat = target[lmask]  # (M,)
        if pred_flat.numel() > 0:
            losses["expr"] = F.cross_entropy(pred_flat, target_flat)

    task_mask = batch["va_mask"].to(features.device)
    if task_mask.any():
        pred = out["va"][task_mask]  # (N, W, 2)
        lmask = label_mask[task_mask]
        target = batch["label_va"].to(features.device)[task_mask]  # (N, W, 2)
        pv, pa = pred[lmask][:, 0], pred[lmask][:, 1]
        tv, ta = target[lmask][:, 0], target[lmask][:, 1]
        if pv.numel() > 0:

            def _ccc_loss(p, t):
                cov = ((p - p.mean()) * (t - t.mean())).mean()
                ccc = (2 * cov) / (
                    p.var(unbiased=False)
                    + t.var(unbiased=False)
                    + (p.mean() - t.mean()) ** 2
                    + 1e-8
                )
                return 1 - ccc

            losses["va"] = 0.5 * (_ccc_loss(pv, tv) + _ccc_loss(pa, ta))

    task_mask = batch["au_mask"].to(features.device)
    if task_mask.any():
        pred = out["au"][task_mask]  # (N, W, 12)
        lmask = label_mask[task_mask]
        target = batch["label_au"].to(features.device)[task_mask]  # (N, W, 12)
        pred_flat = pred[lmask]  # (M, 12)
        target_flat = target[lmask]  # (M, 12)
        if pred_flat.numel() > 0:
            losses["au"] = F.binary_cross_entropy_with_logits(pred_flat, target_flat)

    return losses, out
