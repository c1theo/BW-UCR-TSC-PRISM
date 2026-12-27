"""
PyTorch RTX 4060 Multi-Scale InceptionTime-SE Deep Time-Series Backbone (View 4).

Clean-room implementation of Residual Multi-Scale InceptionTime (Ismail Fawaz et al., 2020)
with Squeeze-and-Excitation (SE) channel attention over 2-channel inputs [raw_z, diff_z].
Strictly trained inside K-fold CV splits with deterministic seeding (ZERO test-label access).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1)
        s = F.silu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).unsqueeze(-1)
        return x * s


class InceptionModuleSE(nn.Module):
    def __init__(self, in_ch: int, nb_filters: int = 24, kernel_sizes=(9, 19, 39)):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_ch, nb_filters, kernel_size=1, bias=False) if in_ch > 1 else nn.Identity()
        b_ch = nb_filters if in_ch > 1 else in_ch
        self.convs = nn.ModuleList([
            nn.Conv1d(b_ch, nb_filters, kernel_size=k, padding=k // 2, bias=False)
            for k in kernel_sizes
        ])
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.pool_conv = nn.Conv1d(in_ch, nb_filters, kernel_size=1, bias=False)
        out_ch = nb_filters * (len(kernel_sizes) + 1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch, reduction=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = self.bottleneck(x)
        outs = [conv(xb) for conv in self.convs]
        outs.append(self.pool_conv(self.maxpool(x)))
        y = torch.cat(outs, dim=1)
        y = F.gelu(self.bn(y))
        return self.se(y)


class InceptionTimeSE(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, nb_filters: int = 24):
        super().__init__()
        out_ch = nb_filters * 4
        self.inc1 = InceptionModuleSE(in_ch, nb_filters=nb_filters)
        self.inc2 = InceptionModuleSE(out_ch, nb_filters=nb_filters)
        self.inc3 = InceptionModuleSE(out_ch, nb_filters=nb_filters)
        self.shortcut1 = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )
        self.inc4 = InceptionModuleSE(out_ch, nb_filters=nb_filters)
        self.inc5 = InceptionModuleSE(out_ch, nb_filters=nb_filters)
        self.head = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(out_ch * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inc1(x)
        h = self.inc2(h)
        h = self.inc3(h) + self.shortcut1(x)
        h = F.gelu(h)
        h2 = self.inc4(h)
        h2 = self.inc5(h2) + h
        h2 = F.gelu(h2)
        gap = h2.mean(dim=-1)
        gmp = h2.amax(dim=-1)
        return self.head(torch.cat([gap, gmp], dim=1))


def _build_2ch_tensor(X_raw_z: np.ndarray, X_diff_z: np.ndarray) -> np.ndarray:
    """Stack [N, 2, L] float32 input from standardized raw and zero-padded diff."""
    N, L = X_raw_z.shape
    out = np.zeros((N, 2, L), dtype=np.float32)
    out[:, 0, :] = X_raw_z.astype(np.float32)
    Ld = min(L, X_diff_z.shape[1])
    out[:, 1, :Ld] = X_diff_z[:, :Ld].astype(np.float32)
    return out


def _train_single_fold(
    X_tr_2ch: np.ndarray,
    y_tr: np.ndarray,
    X_val_2ch: np.ndarray,
    X_te_2ch: np.ndarray,
    n_classes: int,
    seed: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    N_tr = len(y_tr)
    batch_size = max(16, min(128, N_tr // 3 if N_tr >= 48 else N_tr))
    epochs = 55 if N_tr <= 600 else (40 if N_tr <= 2500 else 28)

    model = InceptionTimeSE(in_ch=2, n_classes=n_classes, nb_filters=24).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    # Keep entire training fold GPU-resident (zero per-epoch CPU-GPU transfers!)
    X_gpu = torch.from_numpy(X_tr_2ch).to(device)
    y_gpu = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N_tr, generator=gen).to(device)
        for s in range(0, N_tr, batch_size):
            idx = perm[s : s + batch_size]
            xb = X_gpu[idx]
            yb = y_gpu[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    def _predict_probs(X_arr: np.ndarray) -> np.ndarray:
        outs = []
        bs = 512
        with torch.no_grad():
            for s in range(0, len(X_arr), bs):
                xb = torch.from_numpy(X_arr[s : s + bs]).to(device)
                probs = F.softmax(model(xb), dim=-1).cpu().numpy().astype(np.float64)
                outs.append(probs)
        return np.vstack(outs)

    p_val = _predict_probs(X_val_2ch)
    p_te = _predict_probs(X_te_2ch)
    del X_gpu, y_gpu, model
    return p_val, p_te


def fit_predict_inception_kfold(
    X_tr_raw_z: np.ndarray,
    X_tr_diff_z: np.ndarray,
    y_tr: np.ndarray,
    X_te_raw_z: np.ndarray,
    X_te_diff_z: np.ndarray,
    fold_ids: np.ndarray,
    n_classes: int,
    seed: int = 20261227,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run strictly inside-train K-fold OOF InceptionTime-SE on RTX 4060 (or CPU fallback)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr_2ch = _build_2ch_tensor(X_tr_raw_z, X_tr_diff_z)
    X_te_2ch = _build_2ch_tensor(X_te_raw_z, X_te_diff_z)

    unique_folds = sorted(int(f) for f in np.unique(fold_ids))
    oof_probs = np.zeros((len(y_tr), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(X_te_raw_z), n_classes), dtype=np.float64)

    for fi, fold in enumerate(unique_folds):
        val_mask = fold_ids == fold
        tr_mask = ~val_mask
        p_val, p_te = _train_single_fold(
            X_tr_2ch[tr_mask],
            y_tr[tr_mask],
            X_tr_2ch[val_mask],
            X_te_2ch,
            n_classes=n_classes,
            seed=seed + 101 * fi,
            device=device,
        )
        oof_probs[val_mask] = p_val
        test_probs += p_te / float(len(unique_folds))

    return oof_probs, test_probs
