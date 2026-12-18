#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train MSPformer on the ERA5 EU-50 dataset.

Example
-------
python eu50/train.py \
  --h5_path ./data/eu50.h5 \
  --save_root ./checkpoints/eu50 \
  --batch_size 6 --epochs 200 --lr 0.001 --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _value = os.environ.get(_name, "")
    if (not _value.isdigit()) or int(_value) <= 0:
        os.environ[_name] = "1"
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

from mspformer import MSPformer

#  fixed statistics from the Western Europe training data
TP_MAX = 0.024250908
WIND_MAX = 57.93521987
T2M_MEAN = 284.7477378
T2M_STD = 6.28920257
EPS = 1e-6


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ERA5Dataset(Dataset):
    """Six hourly inputs and one hourly precipitation target."""
    def __init__(self, h5_path: str, split: str = "train"):
        self.h5_path = h5_path
        self.split = split
        with h5py.File(h5_path, "r") as f:
            group = f[f"/{split}"]
            for key in ("tp_images", "u100_images", "v100_images", "t2m_images"):
                if key not in group:
                    raise KeyError(f"/{split}/{key} missing")
            self.n = int(group["tp_images"].shape[0])

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        with h5py.File(self.h5_path, "r") as f:
            group = f[f"/{self.split}"]
            tp = np.asarray(group["tp_images"][idx, :7, :96, :96], dtype=np.float32)
            u100 = np.asarray(group["u100_images"][idx, :6, :96, :96], dtype=np.float32)
            v100 = np.asarray(group["v100_images"][idx, :6, :96, :96], dtype=np.float32)
            t2m = np.asarray(group["t2m_images"][idx, :6, :96, :96], dtype=np.float32)

        ws100 = np.sqrt(u100 * u100 + v100 * v100).astype(np.float32)
        tp = tp / (TP_MAX + EPS)
        ws100 = ws100 / (WIND_MAX + EPS)
        t2m = (t2m - T2M_MEAN) / (T2M_STD + EPS)

        x = np.stack([tp[:6], ws100, t2m], axis=1).astype(np.float32, copy=False)
        y = tp[6:7, None, :, :].astype(np.float32, copy=False)
        return torch.from_numpy(x), torch.from_numpy(y)


def atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def validate(model, loader, device, criterion):
    model.eval()
    total, n = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x)
        loss = criterion(pred, y)
        bs = x.shape[0]
        total += float(loss) * bs
        n += bs
    return total / max(1, n)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--h5_path", required=True)
    p.add_argument("--save_root", default="./checkpoints")
    p.add_argument("--batch_size", type=int, default=6)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split_seed", type=int, default=123)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", choices=("auto", "none"), default="none")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    full = ERA5Dataset(args.h5_path, "train")
    n_total = len(full)
    n_val = max(1, int(n_total * 0.1))
    n_train = n_total - n_val
    train_ds, val_ds = random_split(
        full,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(args.split_seed),
    )

    common = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=str(args.device).startswith("cuda"),
        drop_last=False,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)

    model = MSPformer(
        in_ch=3, d=128, scales=(4, 8, 16), H=96, W=96,
        T_in=6, T_out=1, num_heads=8, depth=4,
    )

    # Fix the training RNG independently of parameter initialization.
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-4
    )

    save_dir = Path(args.save_root)
    save_dir.mkdir(parents=True, exist_ok=True)
    latest = save_dir / "latest.pt"
    start_epoch, best_val, bad = 1, float("inf"), 0
    best_path, history = None, []

    if args.resume == "auto" and latest.exists():
        ckpt = torch.load(latest, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val = float(ckpt["best_val"])
        bad = int(ckpt["early_counter"])
        best_path = ckpt.get("best_path")
        history = ckpt.get("history", [])

    xb, yb = next(iter(train_loader))
    model.eval()
    with torch.no_grad():
        check = model(xb[:1].to(device))
    print(f"[DATA] train={n_train} val={n_val}")
    print(f"[INPUT] {tuple(xb.shape)} [tp,ws100,t2m]")
    print(f"[TARGET] {tuple(yb.shape)}")
    print(f"[FORWARD] {tuple(check.shape)} finite={bool(torch.isfinite(check).all())}")
    print(f"[PARAMS] {sum(p.numel() for p in model.parameters()) / 1e6:.6f} M")

    if args.epochs == 0:
        return

    csv_path = save_dir / "train_log.csv"
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_sum, train_n = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            bs = x.shape[0]
            train_sum += float(loss) * bs
            train_n += bs

        train_loss = train_sum / max(1, train_n)
        val_loss = validate(model, val_loader, device, criterion)
        scheduler.step(val_loss)
        lr_now = float(optimizer.param_groups[0]["lr"])

        if val_loss < best_val:
            best_val = val_loss
            bad = 0
            if best_path and os.path.isfile(best_path):
                try:
                    os.remove(best_path)
                except OSError:
                    pass
            best_path = str(save_dir / f"best_epoch_{epoch:03d}_valloss_{val_loss:.8f}.pt")
            atomic_save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_val": best_val,
                "seed": args.seed,
                "split_seed": args.split_seed,
            }, best_path)
            print("[BEST]", best_path)
        else:
            bad += 1

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": lr_now,
            "best_val": best_val,
            "early_counter": bad,
        }
        history.append(row)
        atomic_save({
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val": best_val,
            "early_counter": bad,
            "best_path": best_path,
            "history": history,
            "seed": args.seed,
            "split_seed": args.split_seed,
        }, latest)

        exists = csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(row)

        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] "
            f"Train={train_loss:.8f} Val={val_loss:.8f} "
            f"LR={lr_now:.3e} Best={best_val:.8f} ES={bad}/15 "
            f"Time={time.time()-t0:.1f}s"
        )
        if bad >= 15:
            print("[EARLY STOP]")
            break

    (save_dir / "training_summary.json").write_text(
        json.dumps({
            "best_val": best_val,
            "best_path": best_path,
            "seed": args.seed,
            "split_seed": args.split_seed,
        }, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
