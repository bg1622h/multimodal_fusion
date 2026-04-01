import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score


class base_metric(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config

    def calculate_statistic(self, batch):
        return None

    def forward(self, batch):
        return None

    def get_statistic(self):
        return None


class accuracy_metric(base_metric):  # per step
    def __init__(self, config: dict):
        super().__init__(config)

    def forward(self, batch):
        fusion_preds = torch.argmax(batch["out"]["output"], dim=1)
        return (fusion_preds == batch["labels"]).float().mean().item()


class recall_statistic(
    base_metric
):  # UAR/acc-7 per epoch and statistic for all classes
    def __init__(self, config: dict):
        super().__init__(config)
        self.right_predict = {key: 0 for key in config}
        self.all_predict = {key: 0 for key in config}

    def calculate_statistic(self, batch):
        fusion_preds = torch.argmax(batch["out"]["output"], dim=1)
        for pred, label in zip(fusion_preds, batch["labels"]):
            pred = pred.item()
            label = label.item()
            self.all_predict[self.config[label]] += 1
            if pred == label:
                self.right_predict[self.config[label]] += 1
        return None

    def get_statistic(self):
        out = {
            f"Recall_{key}": self.right_predict[key] / self.all_predict[key]
            for key in self.config
        }
        result = sum([out[f"Recall_{key}"] for key in self.config]) / len(self.config)
        out["UAR"] = result
        self.right_predict = {key: 0 for key in self.config}
        self.all_predict = {key: 0 for key in self.config}
        return out


class acc2_statistic(base_metric):  # per-epoch accuracy statistic
    def __init__(self, config: dict):
        super().__init__(config)
        self.right_predict = 0
        self.all_predict = 0

    def calculate_statistic(self, batch):
        fusion_preds = torch.argmax(batch["out"]["output"], dim=1)
        self.all_predict += fusion_preds.shape[0]
        self.right_predict += (fusion_preds == batch["labels"]).float().sum().item()
        return None

    def get_statistic(self):
        out = {}
        out["acc-2"] = self.right_predict / self.all_predict
        self.right_predict = 0
        self.all_predict = 0
        return out


class f1_statistic(base_metric):  # per-epoch F1 and WF1 statistic
    def __init__(self, config: dict):
        super().__init__(config)
        self.stat_predictions = []
        self.stat_labels = []

    def calculate_statistic(self, batch):
        fusion_preds = torch.argmax(batch["out"]["output"], dim=1)
        self.stat_labels.extend(batch["labels"].detach().cpu().numpy())
        self.stat_predictions.extend(fusion_preds.detach().cpu().numpy())
        return None

    def get_statistic(self):
        out = {}
        out["F1"] = f1_score(self.stat_labels, self.stat_predictions, average="macro")
        out["WF1"] = f1_score(
            self.stat_labels, self.stat_predictions, average="weighted"
        )
        self.stat_labels = []
        self.stat_predictions = []
        return out


class MAE_statistic(base_metric):
    def __init__(self, config: dict):
        super().__init__(config)
        self.sum_stat = None
        self.count = 0

    def calculate_statistic(self, batch):
        preds = batch["out"]["output_regression"]
        targets = batch["labels_real"]

        if self.sum_stat is None:
            self.sum_stat = torch.tensor(0.0, device=preds.device)

        with torch.no_grad():
            self.sum_stat += torch.abs(preds - targets).sum()
            self.count += targets.numel()
        return None

    def get_statistic(self):
        mae = self.sum_stat / self.count
        self.sum_stat = None
        self.count = 0
        return {"MAE": mae.item()}


class acc2_regression_statistic(base_metric):
    def __init__(self, config: dict):
        super().__init__(config)
        self.stat_predictions = []
        self.stat_labels = []

    def calculate_statistic(self, batch):
        preds = batch["out"]["output_regression"]
        targets = batch["labels_real"]
        for pred, real in zip(preds, targets):
            pred = pred[0].item()
            real = real[0].item()
            self.stat_labels.append(real)
            self.stat_predictions.append(pred)
        return None

    def get_statistic(self):
        non_zeros = np.array([i for i, e in enumerate(self.stat_labels) if e != 0])
        self.stat_predictions = np.array(self.stat_predictions)
        self.stat_labels = np.array(self.stat_labels)
        zero_predict = (self.stat_predictions >= 0).astype(int)
        zero_labels = (self.stat_labels >= 0).astype(int)
        acc_2_zero = accuracy_score(zero_predict, zero_labels)

        none_predict = (self.stat_predictions[non_zeros] > 0).astype(int)
        none_labels = (self.stat_labels[non_zeros] > 0).astype(int)
        acc_2_none = accuracy_score(none_predict, none_labels)

        self.stat_predictions = []
        self.stat_labels = []
        return {
            "Has0_acc_2-r": round(acc_2_zero, 4),
            "Non0_acc_2-r": round(acc_2_none, 4),
        }


class acc7_regression_statistic(base_metric):
    def __init__(self, config: dict):
        super().__init__(config)
        self.sum_stat = 0
        self.count = 0

    def calculate_statistic(self, batch):
        from datasets import emotion_to_interval

        preds = batch["out"]["output_regression"]
        targets = batch["labels_real"]
        for pred, real in zip(preds, targets):
            pred = emotion_to_interval(pred[0].item())
            real = emotion_to_interval(real[0].item())
            self.sum_stat += int(pred == real)
            self.count += 1
        return None

    def get_statistic(self):
        acc7 = self.sum_stat / self.count
        self.sum_stat = 0
        self.count = 0
        return {"acc-7-r": acc7}


class f1_regression_statistic(base_metric):  # per-epoch F1 and WF1 statistic
    def __init__(self, config: dict):
        super().__init__(config)
        self.stat_predictions = []
        self.stat_labels = []

    def calculate_statistic(self, batch):
        preds = batch["out"]["output_regression"]
        targets = batch["labels_real"]
        for pred, real in zip(preds, targets):
            pred = pred[0].item()
            real = real[0].item()
            self.stat_labels.append(real)
            self.stat_predictions.append(pred)
        return None

    def get_statistic(self):
        non_zeros = np.array([i for i, e in enumerate(self.stat_labels) if e != 0])
        self.stat_predictions = np.array(self.stat_predictions)
        self.stat_labels = np.array(self.stat_labels)
        zero_predict = (self.stat_predictions >= 0).astype(int)
        zero_labels = (self.stat_labels >= 0).astype(int)
        f1_zero = f1_score(zero_predict, zero_labels, average="weighted")

        none_predict = (self.stat_predictions[non_zeros] > 0).astype(int)
        none_labels = (self.stat_labels[non_zeros] > 0).astype(int)
        f1_none = f1_score(none_predict, none_labels, average="weighted")

        self.stat_predictions = []
        self.stat_labels = []
        return {
            "Has0_F1_score-r": round(f1_zero, 4),
            "Non0_F1_score-r": round(f1_none, 4),
        }
