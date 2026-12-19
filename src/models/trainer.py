"""PyTorch training, validation, checkpointing, and early-stopping engine."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.preprocessing import SequenceScaler
from src.models.patchtst import PatchTSTClassifier, PatchTSTConfig, build_criterion
from src.utils.seed import set_seed


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 60
    early_stopping_patience: int = 12
    grad_clip_norm: float = 1.0
    loss: str = "weighted_ce"
    class_weight_power: float = 1.0  # 1.0=inverse freq, 0.5=sqrt inverse freq (gentler!), 0.0=unweighted
    focal_gamma: float = 2.0
    label_smoothing: float = 0.05
    scheduler: str = "cosine"
    aug_noise_std: float = 0.0
    aug_time_mask_prob: float = 0.0
    aug_channel_drop_prob: float = 0.0
    seed: int = 42
    device: str = "auto"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_class_weights_tensor(
    y_train: np.ndarray,
    num_classes: int,
    device: torch.device,
    power: float = 1.0,
) -> torch.Tensor:
    present = np.unique(y_train)
    weights = np.ones(num_classes, dtype=np.float32)
    if present.size > 0 and power > 0:
        cw = compute_class_weight(class_weight="balanced", classes=present, y=y_train)
        cw = np.power(cw, power)
        cw = cw / np.mean(cw)
        for cls, w in zip(present, cw):
            weights[int(cls)] = float(w)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _augment_batch(xb: torch.Tensor, noise_std: float, mask_prob: float, ch_drop_prob: float) -> torch.Tensor:
    """Lightweight training-only time-series augmentation (never applied on val/test)."""
    out = xb
    if noise_std > 0:
        out = out + torch.randn_like(out) * noise_std
    if mask_prob > 0 and out.size(1) >= 8:
        B, L, C = out.shape
        seg = max(2, L // 8)
        m = (torch.rand(B, device=out.device) < mask_prob)
        if m.any():
            out = out.clone()
            starts = torch.randint(0, max(1, L - seg), (int(m.sum().item()),), device=out.device)
            for bi, st in zip(torch.where(m)[0], starts):
                out[bi, st:st + seg, :] = 0.0
    if ch_drop_prob > 0:
        cm = (torch.rand(out.size(0), 1, out.size(2), device=out.device) > ch_drop_prob).float()
        out = out * cm
    return out


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def train_patchtst(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_cfg: PatchTSTConfig,
    train_cfg: TrainConfig,
    verbose: bool = False,
) -> Tuple[PatchTSTClassifier, SequenceScaler, Dict[str, List[float]], Dict[str, float]]:
    """Train PatchTST with fold-strict scaling, early stopping on val Macro-F1, and history tracking."""
    set_seed(train_cfg.seed)
    device = resolve_device(train_cfg.device)

    scaler = SequenceScaler(method="standard")
    Xtr = scaler.fit_transform(X_train)
    Xva = scaler.transform(X_val)

    train_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(y_train.astype(np.int64)))
    val_ds = TensorDataset(torch.from_numpy(Xva), torch.from_numpy(y_val.astype(np.int64)))

    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=max(train_cfg.batch_size, 128), shuffle=False)

    model = PatchTSTClassifier(model_cfg).to(device)
    cw_tensor = compute_class_weights_tensor(
        y_train, model_cfg.num_classes, device, power=train_cfg.class_weight_power
    )
    criterion = build_criterion(
        loss_name=train_cfg.loss,
        class_weights=cw_tensor if train_cfg.loss in ("weighted_ce", "focal") else None,
        focal_gamma=train_cfg.focal_gamma,
        label_smoothing=train_cfg.label_smoothing,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    if train_cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(train_cfg.epochs, 1), eta_min=train_cfg.lr * 0.05)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }

    best_score = -1.0
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience_cnt = 0

    use_amp = device.type == "cuda"
    amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            if train_cfg.aug_noise_std > 0 or train_cfg.aug_time_mask_prob > 0 or train_cfg.aug_channel_drop_prob > 0:
                xb = _augment_batch(xb, train_cfg.aug_noise_std, train_cfg.aug_time_mask_prob, train_cfg.aug_channel_drop_prob)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            amp_scaler.scale(loss).backward()
            if train_cfg.grad_clip_norm > 0:
                amp_scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
            amp_scaler.step(optimizer)
            amp_scaler.update()
            bs = yb.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_correct += int((logits.argmax(dim=-1) == yb).sum().item())
            tr_total += bs

        tr_loss = tr_loss_sum / max(tr_total, 1)
        tr_acc = tr_correct / max(tr_total, 1)

        # Validation pass
        model.eval()
        va_loss_sum = 0.0
        va_preds = []
        va_targets = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                va_loss_sum += float(loss.item()) * yb.size(0)
                va_preds.append(logits.argmax(dim=-1).cpu().numpy())
                va_targets.append(yb.cpu().numpy())

        yp = np.concatenate(va_preds) if va_preds else np.array([], dtype=np.int64)
        yt = np.concatenate(va_targets) if va_targets else np.array([], dtype=np.int64)
        va_loss = va_loss_sum / max(len(yt), 1)
        va_acc = float(accuracy_score(yt, yp)) if yt.size else 0.0
        va_f1 = float(f1_score(yt, yp, average="macro", zero_division=0)) if yt.size else 0.0

        cur_lr = float(optimizer.param_groups[0]["lr"])
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["val_macro_f1"].append(va_f1)
        history["lr"].append(cur_lr)

        if train_cfg.scheduler == "cosine":
            scheduler.step()
        else:
            scheduler.step(va_f1)

        # Select checkpoint maximizing validation Macro-F1 (tie-break on lower val_loss)
        improved = (va_f1 > best_score + 1e-5) or (abs(va_f1 - best_score) <= 1e-5 and va_loss < best_val_loss)
        if improved:
            best_score = va_f1
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_cnt = 0
        else:
            patience_cnt += 1

        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == train_cfg.epochs):
            print(f"  Epoch {epoch:03d} | tr_loss={tr_loss:.4f} acc={tr_acc:.3f} | val_loss={va_loss:.4f} acc={va_acc:.3f} macro_f1={va_f1:.3f}")

        if patience_cnt >= train_cfg.early_stopping_patience:
            break

    model.load_state_dict(best_state)
    best_metrics = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_score),
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(history["val_acc"][best_epoch - 1]) if best_epoch > 0 else 0.0,
    }
    return model, scaler, history, best_metrics


def predict_proba_torch(
    model: nn.Module,
    X: np.ndarray,
    scaler: SequenceScaler,
    batch_size: int = 256,
    device: str = "auto",
) -> np.ndarray:
    dev = resolve_device(device)
    model = model.to(dev)
    model.eval()
    Xs = scaler.transform(X)
    probs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(Xs), batch_size):
            xb = torch.from_numpy(Xs[i:i + batch_size]).to(dev)
            p = torch.softmax(model(xb), dim=-1).cpu().numpy()
            probs.append(p)
    return np.vstack(probs) if probs else np.zeros((0, 3), dtype=np.float32)


def save_checkpoint(
    model: PatchTSTClassifier,
    scaler: SequenceScaler,
    model_cfg: PatchTSTConfig,
    train_cfg: TrainConfig,
    ckpt_path: str | Path,
    extra_meta: Optional[Dict[str, object]] = None,
) -> Path:
    out = Path(ckpt_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "scaler": scaler.to_dict(),
        "extra_meta": extra_meta or {},
    }
    torch.save(payload, out)
    cfg_path = out.with_suffix(".json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_config": model_cfg.to_dict(),
                "train_config": train_cfg.to_dict(),
                "scaler": scaler.to_dict(),
                "extra_meta": extra_meta or {},
            },
            f,
            indent=2,
            default=str,
        )
    return out


def load_checkpoint(ckpt_path: str | Path, map_location: str = "cpu") -> Tuple[PatchTSTClassifier, SequenceScaler, PatchTSTConfig, Dict[str, object]]:
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    mcfg = PatchTSTConfig.from_dict(payload["model_config"])
    model = PatchTSTClassifier(mcfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    scaler = SequenceScaler.from_dict(payload["scaler"])
    return model, scaler, mcfg, payload.get("extra_meta", {})
