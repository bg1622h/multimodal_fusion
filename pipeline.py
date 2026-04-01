from collections import Counter
from typing import Any, Dict

import torch

from losses import (
    BCELoss,
    CrossEntropyLoss,
    AsymmetricFocalBCELoss,
    MSELoss,
    LossSum,
)
from metrics import (
    accuracy_metric,
    recall_statistic,
    acc2_statistic,
    f1_statistic,
    MAE_statistic,
    acc2_regression_statistic,
    acc7_regression_statistic,
    f1_regression_statistic,
)
from models import BaseModel, BaseLoss, DashFusion
from schedulers import get_warmup_cosine_scheduler, get_warmup_linear
from tqdm import tqdm


class PipelineFactory:
    _models = {
        "DashFusion": DashFusion,
    }
    _loss = {
        "BCELoss": BCELoss,
        "CrossEntropyLoss": CrossEntropyLoss,
        "AsymmetricFocalBCELoss": AsymmetricFocalBCELoss,
        "MSELoss": MSELoss,
        "LossSum": LossSum,
    }
    _optimizers = {
        "adam": lambda config, params: torch.optim.Adam(params, lr=config.get("lr")),
        "adamw": lambda config, params: torch.optim.Adam(
            params, lr=config.get("lr"), weight_decay=config.get("wd")
        ),
        "sgd": lambda config, params: torch.optim.SGD(params, lr=config.get("lr")),
    }

    _schedulers = {
        "CosineAnealingWithWarmUp": get_warmup_cosine_scheduler,
        "LinearWithWarmUp": get_warmup_linear,
    }

    _metrics = {
        "step_accuracy": accuracy_metric,
        "recall_statistic": recall_statistic,
        "acc-2": acc2_statistic,
        "F1": f1_statistic,
        "MAE": MAE_statistic,
        "acc-2-regression": acc2_regression_statistic,
        "acc-7-regression": acc7_regression_statistic,
        "F1-regression": f1_regression_statistic,
    }

    @classmethod
    def create_model(cls, model_type: str, config: dict) -> BaseModel:
        if model_type not in cls._models:
            raise ValueError(
                f"Unknown model type: {model_type}. Available: {list(cls._models.keys())}"
            )
        return cls._models[model_type](config)

    @classmethod
    def create_loss(cls, loss_type: str, config: dict) -> BaseLoss:
        if loss_type not in cls._loss:
            raise ValueError(
                f"Unknown loss type: {loss_type}. Available: {list(cls._loss.keys())}"
            )
        return cls._loss[loss_type](config)

    @classmethod
    def create_optimizer(
        cls, opt_type: str, config: dict, parameters
    ) -> torch.optim.Optimizer:
        if opt_type not in cls._optimizers:
            raise ValueError(
                f"Unknown optimizer type: {opt_type}. Available: {list(cls._optimizers.keys())}"
            )

        return cls._optimizers[opt_type](config, parameters)

    @classmethod
    def create_scheduler(
        cls, scheduler_type: str, optimizer: torch.optim.Optimizer, config: dict
    ) -> torch.optim.lr_scheduler._LRScheduler:
        if scheduler_type not in cls._schedulers:
            raise ValueError(
                f"Unknown scheduler type: {scheduler_type}. Available: {list(cls._schedulers.keys())}"
            )
        return cls._schedulers[scheduler_type](config, optimizer)

    @classmethod
    def create_metric(cls, metric_type: str, config: dict):
        if metric_type not in cls._metrics:
            raise ValueError(
                f"Unknown metric type: {metric_type}. Available: {list(cls._metrics.keys())}"
            )
        return cls._metrics[metric_type](config)


class BasePipeline:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = PipelineFactory.create_model(
            config["model"]["type"], config["model"]["params"]
        )
        self.optimizer = PipelineFactory.create_optimizer(
            config["optimizer"]["type"],
            config["optimizer"]["params"],
            self.model.parameters(),
        )
        self.loss = PipelineFactory.create_loss(
            config["loss"]["type"], config["loss"]["params"]
        )
        self.val_loss = PipelineFactory.create_loss(
            config["val_loss"]["type"], config["val_loss"]["params"]
        )
        self.device = config.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.scheduler = PipelineFactory.create_scheduler(
            config["scheduler"]["type"], self.optimizer, config["scheduler"]["params"]
        )
        self.history = {"train": {}, "val": {}}  # Yet ignore
        self.on_device = config.get("on_device", [])
        self.last_epoch_state = None
        self.metrics = {}
        for metric in config["metrics"]:
            self.metrics[metric["type"]] = PipelineFactory.create_metric(
                metric["type"], metric["params"]
            )
        self.run = None
        self.train_counter = 0.0
        self.val_counter = 0.0

    def train_step(self, batch):
        self.train_counter += 1
        self.model.train()
        for k in self.on_device:
            batch[k] = batch[k].to(self.device)

        outputs = self.model(batch)
        batch["out"] = outputs
        loss = self.loss(batch)
        self.optimizer.zero_grad()
        loss["loss"].backward()
        self.optimizer.step()
        self.scheduler.step()
        metrics = {}
        for name, metric_fn in self.metrics.items():
            out = metric_fn(batch)
            if out is not None:
                metrics[name] = out
            metric_fn.calculate_statistic(batch)

        loss = {k: v.item() for k, v in loss.items()}
        return {"loss": loss, "metric": metrics}

    def validation_step(self, batch):
        self.val_counter += 1
        self.model.eval()
        for k in self.on_device:
            batch[k] = batch[k].to(self.device)
        with torch.no_grad():
            outputs = self.model(batch)
            batch["out"] = outputs
            loss = self.val_loss(batch)

            metrics = {}
            for name, metric_fn in self.metrics.items():
                out = metric_fn(batch)
                if out is not None:
                    metrics[name] = out
                metric_fn.calculate_statistic(batch)

        loss = {k: v.item() for k, v in loss.items()}
        return {"loss": loss, "metric": metrics}

    def log_state(self, mode: str, out: dict, need_lr=True):
        log_out = out.copy()
        log_out = {f"{mode}/{key}": value for key, value in log_out.items()}
        if mode == "train":
            log_out["train_step"] = self.train_counter
            if need_lr:
                log_out["lr"] = self.optimizer.param_groups[0]["lr"]
        else:
            log_out["val_step"] = self.val_counter

    def train_epoch(self, train_loader):
        self.model.train()
        num_batches = len(train_loader)
        epoch_metric = None
        epoch_loss = None
        progress_bar = tqdm(train_loader, desc="Training")
        for batch in progress_bar:
            step_result = self.train_step(batch)
            if epoch_metric is None:
                epoch_metric = step_result["metric"]
            else:
                counter1 = Counter(step_result["metric"])
                counter2 = Counter(epoch_metric)
                epoch_metric = dict(counter1 + counter2)

            if epoch_loss is None:
                epoch_loss = step_result["loss"]
            else:
                counter1 = Counter(step_result["loss"])
                counter2 = Counter(epoch_loss)
                epoch_loss = dict(counter1 + counter2)
            progress_bar.set_postfix(**step_result["loss"] | step_result["metric"])
            self.log_state("train", step_result["loss"] | step_result["metric"])

        epoch_loss = {k: v / num_batches for k, v in epoch_loss.items()}
        epoch_metric = {k: v / num_batches for k, v in epoch_metric.items()}
        for name, metric_fn in self.metrics.items():
            out = metric_fn.get_statistic()
            if out is not None:
                for k, v in out.items():
                    epoch_metric[k] = v
                self.log_state("train", out, need_lr=False)
        return {"loss": epoch_loss, "metric": epoch_metric}

    def validate_epoch(self, val_loader):
        self.model.eval()
        num_batches = len(val_loader)
        epoch_metric = None
        epoch_loss = None
        progress_bar = tqdm(val_loader, desc="Validating")
        for batch in progress_bar:
            step_result = self.validation_step(batch)
            if epoch_metric is None:
                epoch_metric = step_result["metric"]
            else:
                counter1 = Counter(step_result["metric"])
                counter2 = Counter(epoch_metric)
                epoch_metric = dict(counter1 + counter2)

            if epoch_loss is None:
                epoch_loss = step_result["loss"]
            else:
                counter1 = Counter(step_result["loss"])
                counter2 = Counter(epoch_loss)
                epoch_loss = dict(counter1 + counter2)
            progress_bar.set_postfix(**step_result["loss"] | step_result["metric"])
            self.log_state("val", step_result["loss"] | step_result["metric"])

        epoch_loss = {k: v / num_batches for k, v in epoch_loss.items()}
        epoch_metric = {k: v / num_batches for k, v in epoch_metric.items()}
        for name, metric_fn in self.metrics.items():
            out = metric_fn.get_statistic()
            if out is not None:
                for k, v in out.items():
                    epoch_metric[k] = v
                self.log_state("val", out, need_lr=False)

        return {"loss": epoch_loss, "metric": epoch_metric}

    def model_info(self):
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"\nModel architecture:")
        print(self.model)

    def train(
        self,
        train_loader,
        val_loader,
        epochs: int,
        project: str,
        name: str,
        workdir: str,
    ):
        self.train_counter = 0.0
        self.val_counter = 0.0

        self.model_info()
        self.model = self.model.to(self.device)
        self.loss = self.loss.to(self.device)
        self.val_loss = self.val_loss.to(self.device)
        for epoch in range(epochs):
            train_result = self.train_epoch(train_loader)
            val_result = self.validate_epoch(val_loader)
            self._log_epoch(epoch, train_result, val_result)

    def format_delta(self, x):
        if x < 0:
            return str(x)
        else:
            return "+" + str(x)

    def _log_epoch(self, epoch, train_result, val_result):
        if self.last_epoch_state is None:
            self.last_epoch_state = {"train": train_result, "val": val_result}
        print("=" * 50)
        print(f"Epoch {epoch + 1}/{self.config.get('epochs', '?')}:")

        train_str = "  Train:\n"
        train_str += "    Loss:\n"

        for name, value in train_result["loss"].items():
            train_str += f"      {name}: {value:.4f} ({self.format_delta(value - self.last_epoch_state['train']['loss'][name])})\n"

        train_str += "    Metrics:\n"

        for name, value in train_result["metric"].items():
            train_str += f"      {name}: {value:.4f} ({self.format_delta(value - self.last_epoch_state['train']['metric'][name])})\n"

        print(train_str.rstrip())

        train_str = "  Val:\n"
        train_str += "    Loss:\n"

        for name, value in val_result["loss"].items():
            train_str += f"      {name}: {value:.4f} ({self.format_delta(value - self.last_epoch_state['val']['loss'][name])})\n"

        train_str += "    Metrics:\n"

        for name, value in val_result["metric"].items():
            train_str += f"      {name}: {value:.4f} ({self.format_delta(value - self.last_epoch_state['val']['metric'][name])})\n"

        print(train_str.rstrip())
        print("=" * 50)
        self.last_epoch_state["train"] = train_result
        self.last_epoch_state["val"] = val_result
