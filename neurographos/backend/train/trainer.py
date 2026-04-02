"""Training loop for NeuroGraph OS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import wandb
import yaml
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch_geometric.loader import DataLoader

from backend.explain.gnn_explainer import ConnectomeExplainer
from backend.train.losses import MultiTaskLoss


@dataclass(slots=True)
class TrainerConfig:
    """Trainer configuration loaded from YAML."""

    epochs: int
    learning_rate: float
    weight_decay: float
    patience: int
    max_grad_norm: float
    lambda_disorder: float
    lambda_cognitive: float
    lambda_reconstruction: float
    device: str
    project: str


class Trainer:
    """Production-style trainer with AMP, schedulers, and early stopping."""

    def __init__(self, model: nn.Module, config_path: str | Path) -> None:
        with Path(config_path).open("r", encoding="utf-8") as file:
            cfg = yaml.safe_load(file)
        self.config = TrainerConfig(**cfg)
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.optimizer = AdamW(self.model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        self.scheduler = CosineAnnealingWarmRestarts(self.optimizer, T_0=10)
        self.scaler = GradScaler(enabled=self.device.type == "cuda")
        self.criterion = MultiTaskLoss(
            lambda_disorder=self.config.lambda_disorder,
            lambda_cognitive=self.config.lambda_cognitive,
            lambda_reconstruction=self.config.lambda_reconstruction,
        )
        self.best_auc = float("-inf")
        self.bad_epochs = 0
        wandb.init(project=self.config.project, config=cfg)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict[str, Any]:
        """Train until early stopping."""

        history: dict[str, list[float]] = {"train_loss": [], "val_auc": []}
        for epoch in range(self.config.epochs):
            train_loss = self._train_epoch(train_loader, epoch)
            val_auc = self._validate(val_loader)
            self.scheduler.step(epoch + 1)
            history["train_loss"].append(train_loss)
            history["val_auc"].append(val_auc)
            wandb.log({"epoch": epoch, "train_loss": train_loss, "val_auc": val_auc})
            if val_auc > self.best_auc:
                self.best_auc = val_auc
                self.bad_epochs = 0
                torch.save(self.model.state_dict(), "best_model.pt")
            else:
                self.bad_epochs += 1
            if self.bad_epochs >= self.config.patience:
                break
        return history

    def explain_samples(self, loader: DataLoader, n_samples: int = 3) -> list[dict[str, Any]]:
        """Run GNNExplainer on held-out samples after training."""

        explainer = ConnectomeExplainer(self.model)
        results: list[dict[str, Any]] = []
        for idx, batch in enumerate(loader):
            if idx >= n_samples:
                break
            batch = batch.to(self.device)
            explanation = explainer.explain(batch)
            results.append({"subject_id": getattr(batch, "subject_id", f"sample-{idx}"), "explanation": explanation})
        return results

    def _train_epoch(self, loader: DataLoader, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        for step, batch in enumerate(loader):
            batch = batch.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=self.device.type == "cuda"):
                outputs = self.model(
                    x=batch.x,
                    edge_index=batch.edge_index,
                    edge_attr=batch.edge_attr,
                    adjacency=batch.adjacency,
                    batch=batch.batch,
                    modality=getattr(batch, "modality", "fmri"),
                )
                loss = self.criterion(
                    outputs["disorder_logits"],
                    outputs["cognitive_logits"],
                    outputs["reconstruction"],
                    batch.disorder_label,
                    batch.cognitive_label,
                    batch.reconstruction_target,
                )
                total = loss.total + outputs["pooling_aux_loss"].mean()
            self.scaler.scale(total).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += float(total.detach().cpu())
            if step == 0:
                self._log_connectome(batch, outputs, epoch)
        return total_loss / max(len(loader), 1)

    def _validate(self, loader: DataLoader) -> float:
        self.model.eval()
        y_true: list[int] = []
        y_score: list[list[float]] = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                outputs = self.model(
                    x=batch.x,
                    edge_index=batch.edge_index,
                    edge_attr=batch.edge_attr,
                    adjacency=batch.adjacency,
                    batch=batch.batch,
                    modality=getattr(batch, "modality", "fmri"),
                )
                y_true.extend(batch.disorder_label.detach().cpu().tolist())
                y_score.extend(outputs["disorder_probs"].detach().cpu().tolist())
        return float(roc_auc_score(y_true, y_score, multi_class="ovr")) if len(set(y_true)) > 1 else 0.5

    def _log_connectome(self, batch: Any, outputs: dict[str, torch.Tensor], epoch: int) -> None:
        adjacency = batch.adjacency[0] if batch.adjacency.dim() == 3 else batch.adjacency
        wandb.log(
            {
                "epoch": epoch,
                "connectome": wandb.Image(adjacency.detach().cpu().numpy(), caption=f"Adjacency epoch {epoch}"),
                "embedding_norm": outputs["graph_embedding"].norm().item(),
            }
        )
