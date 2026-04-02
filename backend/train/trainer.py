"""Training loop for NeuroGraph OS models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import wandb
import yaml
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch_geometric.data import Data

from backend.explain.gnn_explainer import ConnectomeExplainer
from backend.train.losses import LossBreakdown, MultiTaskLoss


@dataclass(slots=True)
class TrainerConfig:
    """Runtime training configuration."""

    epochs: int
    lr: float
    weight_decay: float
    patience: int
    max_grad_norm: float
    use_wandb: bool
    project_name: str


class EarlyStopping:
    """Track validation AUC and stop when progress stalls."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best_score = -float("inf")
        self.counter = 0
        self.best_state: dict[str, torch.Tensor] | None = None

    def step(self, score: float, model: nn.Module) -> bool:
        """Return True when training should stop."""

        if score > self.best_score:
            self.best_score = score
            self.counter = 0
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return False
        self.counter += 1
        return self.counter >= self.patience


class Trainer:
    """Train NeuroGraph OS models with mixed precision and logging."""

    def __init__(self, model: nn.Module, config_path: str | Path) -> None:
        self.model = model
        self.config = self._load_config(config_path)
        self.optimizer = AdamW(model.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay)
        self.scheduler = CosineAnnealingWarmRestarts(self.optimizer, T_0=10)
        self.loss_fn = MultiTaskLoss()
        self.scaler = GradScaler(enabled=torch.cuda.is_available())
        self.early_stopping = EarlyStopping(patience=self.config.patience)
        self.explainer = ConnectomeExplainer(model)

    def fit(
        self,
        train_data: Iterable[tuple[Data, torch.Tensor, torch.Tensor]],
        val_data: Iterable[tuple[Data, torch.Tensor, torch.Tensor]],
        device: torch.device | str = "cpu",
    ) -> dict[str, float]:
        """Train the model and return best validation metrics."""

        device = torch.device(device)
        train_data = list(train_data)
        val_data = list(val_data)
        self.model.to(device)
        if self.config.use_wandb:
            wandb.init(project=self.config.project_name, config=self.config.__dict__)

        best_metrics = {"val_auc": 0.0}
        for epoch in range(self.config.epochs):
            train_losses = self._run_epoch(train_data, device=device, training=True, epoch=epoch)
            val_losses, val_auc = self._validate(val_data, device=device, epoch=epoch)
            self.scheduler.step(epoch + 1)
            best_metrics["val_auc"] = max(best_metrics["val_auc"], val_auc)
            self._log_epoch(epoch, train_losses, val_losses, val_auc)
            if self.early_stopping.step(val_auc, self.model):
                break

        if self.early_stopping.best_state is not None:
            self.model.load_state_dict(self.early_stopping.best_state)
        return best_metrics

    def _run_epoch(
        self,
        dataset: Iterable[tuple[Data, torch.Tensor, torch.Tensor]],
        device: torch.device,
        training: bool,
        epoch: int,
    ) -> dict[str, float]:
        self.model.train(training)
        aggregate = {"total": 0.0, "disorder": 0.0, "cognitive": 0.0, "reconstruction": 0.0}
        count = 0
        for graph, disorder_target, cognitive_target in dataset:
            graph = graph.to(device)
            disorder_target = disorder_target.to(device)
            cognitive_target = cognitive_target.to(device)
            reconstruction_target = graph.fc.reshape(-1)[:512]

            if training:
                self.optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=torch.cuda.is_available()):
                output = self.model(graph, modality=getattr(graph, "modality", "fmri"))
                breakdown = self.loss_fn(
                    output.disorder_logits,
                    output.cognitive_logits,
                    output.reconstruction,
                    disorder_target,
                    cognitive_target,
                    reconstruction_target,
                )
            if training:
                self.scaler.scale(breakdown.total).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()

            self._accumulate_losses(aggregate, breakdown)
            count += 1

            if self.config.use_wandb and count == 1:
                explanation = self.explainer.explain_graph(graph, modality=getattr(graph, "modality", "fmri"))
                wandb.log(
                    {
                        "epoch": epoch,
                        "train/connectome_mean": float(graph.fc.mean().item()),
                        "train/explanation_mean": float(explanation.edge_mask.mean()),
                    }
                )

        return {key: value / max(count, 1) for key, value in aggregate.items()}

    def _validate(
        self,
        dataset: Iterable[tuple[Data, torch.Tensor, torch.Tensor]],
        device: torch.device,
        epoch: int,
    ) -> tuple[dict[str, float], float]:
        self.model.eval()
        losses = self._run_epoch(dataset, device=device, training=False, epoch=epoch)
        y_true: list[int] = []
        y_score: list[np.ndarray] = []
        with torch.no_grad():
            for graph, disorder_target, _ in dataset:
                graph = graph.to(device)
                output = self.model(graph, modality=getattr(graph, "modality", "fmri"))
                y_true.append(int(disorder_target.item()))
                y_score.append(output.disorder_probs.detach().cpu().numpy())
        try:
            val_auc = float(roc_auc_score(y_true, np.stack(y_score), multi_class="ovr"))
        except ValueError:
            val_auc = 0.5
        return losses, val_auc

    def _log_epoch(
        self,
        epoch: int,
        train_losses: dict[str, float],
        val_losses: dict[str, float],
        val_auc: float,
    ) -> None:
        if not self.config.use_wandb:
            return
        wandb.log(
            {
                "epoch": epoch,
                "train/loss": train_losses["total"],
                "train/disorder": train_losses["disorder"],
                "train/cognitive": train_losses["cognitive"],
                "train/reconstruction": train_losses["reconstruction"],
                "val/loss": val_losses["total"],
                "val/disorder": val_losses["disorder"],
                "val/cognitive": val_losses["cognitive"],
                "val/reconstruction": val_losses["reconstruction"],
                "val/auc": val_auc,
            }
        )

    @staticmethod
    def _accumulate_losses(aggregate: dict[str, float], breakdown: LossBreakdown) -> None:
        aggregate["total"] += float(breakdown.total.item())
        aggregate["disorder"] += float(breakdown.disorder.item())
        aggregate["cognitive"] += float(breakdown.cognitive.item())
        aggregate["reconstruction"] += float(breakdown.reconstruction.item())

    @staticmethod
    def _load_config(config_path: str | Path) -> TrainerConfig:
        with Path(config_path).open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        return TrainerConfig(
            epochs=int(raw["epochs"]),
            lr=float(raw["lr"]),
            weight_decay=float(raw["weight_decay"]),
            patience=int(raw["patience"]),
            max_grad_norm=float(raw["max_grad_norm"]),
            use_wandb=bool(raw["use_wandb"]),
            project_name=str(raw["project_name"]),
        )
