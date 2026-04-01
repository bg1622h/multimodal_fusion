import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_metric_learning.losses.ntxent_loss import NTXentLoss

from models import BaseLoss


class BCELoss(BaseLoss):
    def __init__(self, config: dict):
        super().__init__(config)
        self.class_weight = config.get("class_weights", None)
        self.cls_loss = nn.BCEWithLogitsLoss(pos_weight=self.class_weight)

    def forward(self, batch):
        cls = self.cls_loss(batch["out"]["output"], batch["labels_onehot"])
        return {
            "loss": cls,
        }


class CrossEntropyLoss(BaseLoss):
    def __init__(self, config: dict):
        super().__init__(config)
        self.class_weight = config.get("class_weights", None)
        self.cls_loss = nn.CrossEntropyLoss(weight=self.class_weight)

    def forward(self, batch):
        cls = self.cls_loss(batch["out"]["output"], batch["labels"])
        return {
            "loss": cls,
        }


class AsymmetricFocalBCELoss(BaseLoss):
    def __init__(self, config):
        super().__init__(config)
        self.gamma_pos = config.get("gamma_pos", 0.0)
        self.gamma_neg = config.get("gamma_neg", 4.0)
        self.eps = 1e-8

    def forward(self, batch):
        logits = batch["out"]["output"]
        targets = batch["labels_onehot"].float()

        probs = torch.sigmoid(logits)

        pos_loss = (
            -targets * ((1 - probs) ** self.gamma_pos) * torch.log(probs + self.eps)
        )

        neg_loss = (
            -(1 - targets) * (probs**self.gamma_neg) * torch.log(1 - probs + self.eps)
        )

        loss = pos_loss + neg_loss
        return {"loss": loss.mean()}


class MSELoss(BaseLoss):
    def __init__(self, config: dict):
        super().__init__(config)
        self.loss = nn.MSELoss()

    def forward(self, batch):
        return {
            "loss": self.loss(batch["out"]["output_regression"], batch["labels_real"]),
        }


class SemanticAlignMentLoss(BaseLoss):
    def __init__(self, config: dict):
        super().__init__(config)
        self.loss = NTXentLoss(config["temp"])

    def get_loss(self, embed1, embed2):  # (N,D), (N,D)
        N = embed1.shape[0]
        embed1 = F.normalize(embed1, dim=1)
        embed2 = F.normalize(embed2, dim=1)
        embeddings = torch.cat([embed1, embed2], dim=0)
        pos_pairs = torch.cat(
            [
                torch.arange(N),
                torch.arange(N),
            ]
        ).to(embed1.device)
        loss = self.loss(
            embeddings,
            labels=pos_pairs,
        )
        return loss

    def forward(self, batch_all):
        batch = batch_all["out"]
        loss = (
            self.get_loss(batch["mean_text"], batch["mean_audio"])
            + self.get_loss(batch["mean_audio"], batch["mean_text"])
        ) / 2.0 + (
            self.get_loss(batch["mean_text"], batch["mean_video"])
            + self.get_loss(batch["mean_video"], batch["mean_text"])
        ) / 2.0
        return {
            "loss": loss,
        }


class SupervisedLoss(BaseLoss):
    def __init__(self, config: dict):
        super().__init__(config)
        self.loss = NTXentLoss(config["temp"])

    def get_loss(self, embed1, embed2, embed3, embed4, labels):  # (N,D), (N,D)
        N = embed1.shape[0]
        embed1 = F.normalize(embed1, dim=1)
        embed2 = F.normalize(embed2, dim=1)
        embed3 = F.normalize(embed3, dim=1)
        embed4 = F.normalize(embed4, dim=1)
        embeddings = torch.cat([embed1, embed2, embed3, embed4], dim=0)
        pos_pairs = torch.cat([labels, labels, labels, labels]).to(embed1.device)
        loss = self.loss(
            embeddings,
            labels=pos_pairs,
        )
        return loss

    def forward(self, batch_all):
        labels = batch_all["labels"]
        batch = batch_all["out"]
        loss = self.get_loss(
            batch["mean_text"],
            batch["mean_audio"],
            batch["mean_video"],
            batch["mean_aligned"],
            labels,
        )
        return {
            "loss": loss,
        }


class LossSum(BaseLoss):
    _loss = {
        "BCELoss": BCELoss,
        "CrossEntropyLoss": CrossEntropyLoss,
        "AsymmetricFocalBCELoss": AsymmetricFocalBCELoss,
        "MSELoss": MSELoss,
        "SemanticAlignMentLoss": SemanticAlignMentLoss,
        "SupervisedLoss": SupervisedLoss,
    }

    def __init__(self, config: dict):
        super().__init__(config)
        self.weights = []
        self.losses = []
        self.loss_names = []
        for loss_config in config:
            if loss_config["type"] not in self._loss:
                raise ValueError(
                    f"Unknown loss type: {loss_config['type']}. Available: {list(self._loss.keys())}"
                )
            self.weights.append(loss_config["weight"])
            self.losses.append(self._loss[loss_config["type"]](loss_config["params"]))
            self.loss_names.append(loss_config["type"])

    def forward(self, batch):
        result = {}
        total_loss = 0.0
        for i in range(len(self.weights)):
            part_loss = self.weights[i] * self.losses[i](batch)["loss"]
            total_loss += part_loss
            result[self.loss_names[i]] = part_loss
        result["model_loss"] = batch["out"].get(
            "model_loss", torch.tensor(0.0, device=total_loss.device)
        )
        result["loss"] = total_loss + result["model_loss"]
        if result["model_loss"] < 0:
            result["model_loss"] *= -1
        return result
