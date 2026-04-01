import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from transformers.optimization import get_linear_schedule_with_warmup


def get_warmup_cosine_scheduler(
    config: dict, optimizer: torch.optim.Optimizer
) -> torch.optim.lr_scheduler._LRScheduler:
    total_steps = config["num_epochs"] * config["len_dataloader"]
    cosine_steps = (total_steps - config["warmup_steps"]) / config["steps"]
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=config["start_factor"],
        total_iters=config["warmup_steps"],
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer, T_max=cosine_steps, eta_min=config["min_lr"]
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[config["warmup_steps"]],
    )
    return scheduler


def get_warmup_linear(config: dict, optimizer: torch.optim.Optimizer):
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config["warmup_steps"],
        num_training_steps=config["num_epochs"] * config["len_dataloader"],
    )
    return scheduler
