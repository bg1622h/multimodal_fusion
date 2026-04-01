from typing import Optional


def add_dataloader(config: dict, batch_size: int, num_workers: int) -> dict:
    config["Dataloader"] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
    }
    return config


def add_dataloader_cmu_mosei(
    config: dict, batch_size: int, num_workers: int, labels_path: str, features_dir: str
) -> dict:
    config["Dataloader"] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "labels": labels_path,
        "features_dir": features_dir,
    }
    return config


def add_model_foal(
    config: dict,
    hidden_dim: int,
    audio_dim: int,
    video_dim: int,
    n_attention_layers: int,
    num_heads: int,
    num_classes: int,
):
    config["model"] = {
        "type": "FoalNet",
        "params": {
            "hidden_dim": hidden_dim,
            "audio_dim": audio_dim,
            "video_dim": video_dim,
            "n_attention_layers": n_attention_layers,
            "num_heads": num_heads,
            "num_classes": num_classes,
        },
    }
    return config


def add_model_multimodal(
    config: dict,
    hidden_dim: int,
    audio_dim: int,
    video_dim: int,
    n_attention_layers: int,
    num_heads: int,
    num_classes: int,
):
    config["model"] = {
        "type": "MultiModalNet",
        "params": {
            "hidden_dim": hidden_dim,
            "audio_dim": audio_dim,
            "video_dim": video_dim,
            "n_attention_layers": n_attention_layers,
            "num_heads": num_heads,
            "num_classes": num_classes,
        },
    }
    return config


def add_model_dashfusion(
    config: dict,
    audio_dim: int,
    video_dim: int,
    text_dim: int,
    temp_alig_num_heads: int,
    num_classes: int,
    hbf_num_blocks: int,
    count_hbf_blocks: int,
    moe_type: str,
):
    config["model"] = {
        "type": "DashFusion",
        "params": {
            "audio_dim": audio_dim,
            "video_dim": video_dim,
            "text_dim": text_dim,
            "projection_kernel_size": 1,
            "temporal_alignment_block": {
                "num_heads": temp_alig_num_heads,
            },
            "hbf": {
                "num_heads": hbf_num_blocks,
            },
            "count_hbf_blocks": count_hbf_blocks,
            "num_classes": num_classes,
            "moe_type": moe_type,
        },
    }
    return config


def add_optimizer_adam(config: dict, lr: float):
    config["optimizer"] = {
        "type": "adam",
        "params": {
            "lr": lr,
        },
    }
    return config


def add_loss_foal(config: dict, loss_name: str, class_weights: Optional[list] = None):
    config[loss_name] = {
        "type": "FoalLoss",
        "params": {
            "class_weights": class_weights,
        },
    }
    return config


def add_CrossEntropyLoss(
    config: dict, loss_name: str, class_weights: Optional[list] = None
):
    config[loss_name] = {
        "type": "CrossEntropyLoss",
        "params": {
            "class_weights": class_weights,
        },
    }
    return config


def add_loss_bce(config: dict, loss_name: str, class_weights: Optional[list] = None):
    config[loss_name] = {
        "type": "BCELoss",
        "params": {
            "class_weights": class_weights,
        },
    }
    return config


def add_AsymmetricFocalBCELoss(config: dict, loss_name: str):
    config[loss_name] = {
        "type": "BCELoss",
        "params": {
            "gamma_pos": 0.0,
            "gamma_neg": 4.0,
        },
    }
    return config


def add_MSELoss(config: dict, loss_name: str):
    config[loss_name] = {
        "type": "MSELoss",
        "params": None,
    }
    return config


def add_semanticLoss(config: dict, loss_name: str, temperature=1.0):
    config[loss_name] = {
        "type": "SemanticAlignMentLoss",
        "params": {
            "temp": temperature,
        },
    }
    return config


def add_SupervisedLoss(config: dict, loss_name: str, temperature=1.0):
    config[loss_name] = {
        "type": "SupervisedLoss",
        "params": {
            "temp": temperature,
        },
    }
    return config


def add_scheduler_cosinewarmup(
    config: dict,
    num_epochs: int,
    len_dataloader: int,
    steps: int,
    start_factor: float,
    warmup_steps: int,
    min_lr: float,
):
    config["scheduler"] = {
        "type": "CosineAnealingWithWarmUp",
        "params": {
            "num_epochs": num_epochs,
            "len_dataloader": len_dataloader,
            "steps": steps,
            "start_factor": start_factor,
            "warmup_steps": warmup_steps,
            "min_lr": min_lr,
        },
    }
    return config


def add_scheduler_linearwarmup(
    config: dict, num_epochs: int, len_dataloader: int, warmup_steps: int
):
    config["scheduler"] = {
        "type": "LinearWithWarmUp",
        "params": {
            "num_epochs": num_epochs,
            "len_dataloader": len_dataloader,
            "warmup_steps": warmup_steps,
        },
    }
    return config


def add_accuracy():
    return {
        "type": "step_accuracy",
        "params": None,
    }


def add_recall_statistic(labels_dict):
    return {
        "type": "recall_statistic",
        "params": labels_dict,
    }


def add_acc2_statistic():
    return {
        "type": "acc-2",
        "params": None,
    }


def add_f1_statistic():
    return {
        "type": "F1",
        "params": None,
    }


def add_MAE_statistic():
    return {
        "type": "MAE",
        "params": None,
    }


def add_acc7_regression_statistic():
    return {
        "type": "acc-7-regression",
        "params": None,
    }


def add_acc2_regression_statistic():
    return {
        "type": "acc-2-regression",
        "params": None,
    }


def add_F1_regresion_statistic():
    return {
        "type": "F1-regression",
        "params": None,
    }
