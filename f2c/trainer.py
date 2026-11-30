"""Training loop: train -> validate every epoch -> early stopping -> test with the best checkpoint.

Run folder (runs/<dataset>/<model>/<run_name>/):
  config.json      the exact merged config
  log.jsonl        one line per epoch (losses, validation metrics, time)
  last.pt          model + optimiser + counters, written every epoch (for --resume)
  best.pt          weights of the best validation epoch
  results.json     final validation and test metrics
  test_ranks.npy   rank of the true item for every test user (for paired significance tests)
  test_users.npy   the matching user indices

Long jobs: set `train.max_hours`. When the budget is used up, the trainer saves last.pt and stops;
re-run the same command with --resume to continue (useful on Kaggle's 12-hour sessions).
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import EvalDataset, TrainDataset, make_splits
from .metrics import metrics_from_ranks, target_ranks
from .models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def evaluate(model, loader, split, device, ks, mask_history: bool):
    """Full-ranking evaluation. Returns (metrics dict, ranks array, user array)."""
    model.eval()
    all_ranks, all_users = [], []
    for b in loader:
        scores = model.predict(b["items"].to(device), b["lengths"].to(device))
        hist = [split.histories[i] for i in b["index"].tolist()] if mask_history else None
        ranks = target_ranks(scores, b["targets"].to(device), hist)
        all_ranks.append(ranks.cpu().numpy())
        all_users.append(split.users[b["index"].numpy()])
    ranks = np.concatenate(all_ranks)
    return metrics_from_ranks(ranks, ks), ranks, np.concatenate(all_users)


@torch.no_grad()
def probe_positions(model, loader, device, ks) -> dict:
    """Gate G2: rank of the true item at EVERY position of held-out sequences, for the student
    (past only) and, if the model has one, the teacher (past + future)."""
    model.eval()
    ranks = {"student": [], "teacher": []}
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        mask = b["targets"] > 0
        tgt = b["targets"][mask]
        if hasattr(model, "hidden_states"):
            f, h = model.hidden_states(b)
            ranks["teacher"].append(target_ranks(model.score(h[mask]), tgt).cpu().numpy())
        else:
            f = model.encode(b["items"])
        ranks["student"].append(target_ranks(model.score(f[mask]), tgt).cpu().numpy())
    out = {}
    for who, rs in ranks.items():
        if rs:
            for k, v in metrics_from_ranks(np.concatenate(rs), ks).items():
                out[f"probe_{who}_{k}"] = v
    return out


class Trainer:
    def __init__(self, cfg: dict, run_dir: Path, resume: bool = False):
        self.cfg, self.run_dir, self.resume = cfg, Path(run_dir), resume
        self.run_dir.mkdir(parents=True, exist_ok=True)
        tcfg, dcfg = cfg["train"], cfg["data"]
        set_seed(cfg["seed"])
        self.device = pick_device(tcfg.get("device", "auto"))

        self.splits = make_splits(cfg)
        L = dcfg["max_len"]
        train_seqs, self.probe_loader = self.splits.train, None
        n_probe = dcfg.get("probe_users") or 0
        if n_probe:                                   # hold these users out of training entirely
            pick = set(np.random.default_rng(cfg["seed"]).choice(len(train_seqs), n_probe, replace=False).tolist())
            probe_seqs = [s for i, s in enumerate(train_seqs) if i in pick]
            train_seqs = [s for i, s in enumerate(train_seqs) if i not in pick]
            self.probe_loader = DataLoader(TrainDataset(probe_seqs, L, "last"), batch_size=tcfg["batch_size"])
        self.train_ds = TrainDataset(train_seqs, L, dcfg.get("train_crop", "last"), cfg["seed"])
        g = torch.Generator().manual_seed(cfg["seed"])
        self.train_loader = DataLoader(self.train_ds, batch_size=tcfg["batch_size"], shuffle=True,
                                       generator=g, num_workers=tcfg.get("num_workers", 0), drop_last=False)
        ebs = cfg["eval"]["batch_size"]
        self.valid_loader = DataLoader(EvalDataset(self.splits.valid, L), batch_size=ebs)
        self.test_loader = DataLoader(EvalDataset(self.splits.test, L), batch_size=ebs)

        self.model = build_model(cfg, self.splits.n_items).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
        self.epoch, self.best_score, self.best_epoch, self.bad_epochs = 0, -1.0, -1, 0
        if resume and (self.run_dir / "last.pt").exists():
            self._load_last()
        (self.run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    # ------------------------------------------------------------------ checkpoints
    def _save_last(self):
        torch.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(), "epoch": self.epoch,
                    "best_score": self.best_score, "best_epoch": self.best_epoch,
                    "bad_epochs": self.bad_epochs, "torch_rng": torch.get_rng_state()},
                   self.run_dir / "last.pt")

    def _load_last(self):
        ck = torch.load(self.run_dir / "last.pt", map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.epoch, self.best_score = ck["epoch"], ck["best_score"]
        self.best_epoch, self.bad_epochs = ck["best_epoch"], ck["bad_epochs"]
        torch.set_rng_state(ck["torch_rng"].cpu())     # map_location may have moved it to the GPU
        print(f"Resumed from epoch {self.epoch} (best {self.best_score:.4f} at epoch {self.best_epoch})")

    def _log(self, row: dict):
        with open(self.run_dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    # ------------------------------------------------------------------ main loop
    def train_epoch(self) -> dict:
        self.model.train()
        sums, n = {}, 0
        for b in self.train_loader:
            b = {k: v.to(self.device) for k, v in b.items()}
            out = self.model.calculate_loss(b)
            self.opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            self.opt.step()
            for k, v in out.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            n += 1
        return {k: v / max(n, 1) for k, v in sums.items()}

    def fit(self) -> dict:
        tcfg, ecfg = self.cfg["train"], self.cfg["eval"]
        sel, ks = ecfg["select_metric"], tuple(ecfg["ks"])
        mask = self.cfg["data"].get("mask_history", False)
        budget = tcfg.get("max_hours")
        start = time.time()
        status = "finished"
        while self.epoch < tcfg["epochs"] and self.bad_epochs < tcfg["patience"]:
            t0 = time.time()
            losses = self.train_epoch()
            self.epoch += 1
            val, _, _ = evaluate(self.model, self.valid_loader, self.splits.valid, self.device, ks, mask)
            improved = val[sel] > self.best_score
            if improved:
                self.best_score, self.best_epoch, self.bad_epochs = val[sel], self.epoch, 0
                torch.save(self.model.state_dict(), self.run_dir / "best.pt")
            else:
                self.bad_epochs += 1
            probe = probe_positions(self.model, self.probe_loader, self.device, ks) if self.probe_loader else {}
            row = {"epoch": self.epoch, **{f"train_{k}": v for k, v in losses.items()},
                   **{f"valid_{k}": v for k, v in val.items()}, **probe, "seconds": round(time.time() - t0, 1)}
            self._log(row)
            self._save_last()
            extra = "".join(f" | probe {w} {probe[f'probe_{w}_NDCG@10']:.4f}"
                            for w in ("student", "teacher") if f"probe_{w}_NDCG@10" in probe)
            print(f"epoch {self.epoch:3d} | loss {losses['loss']:.4f} | valid {sel} {val[sel]:.4f}"
                  f"{' *' if improved else ''}{extra} | {row['seconds']}s")
            if budget and (time.time() - start) / 3600 > budget:
                status = "time_limit"
                print(f"Time budget of {budget} h reached; saved last.pt. Re-run with --resume.")
                break
        if status == "finished":
            return self.test()
        return {"status": status, "epoch": self.epoch}

    def test(self) -> dict:
        ks, mask = tuple(self.cfg["eval"]["ks"]), self.cfg["data"].get("mask_history", False)
        self.model.load_state_dict(torch.load(self.run_dir / "best.pt", map_location=self.device))
        val, _, _ = evaluate(self.model, self.valid_loader, self.splits.valid, self.device, ks, mask)
        test, ranks, users = evaluate(self.model, self.test_loader, self.splits.test, self.device, ks, mask)
        np.save(self.run_dir / "test_ranks.npy", ranks)
        np.save(self.run_dir / "test_users.npy", users)
        res = {"status": "finished", "best_epoch": self.best_epoch, "epochs_run": self.epoch,
               "valid": val, "test": test,
               "n_params": sum(p.numel() for p in self.model.parameters()),
               "device": str(self.device), "split": self.splits.info}
        (self.run_dir / "results.json").write_text(json.dumps(res, indent=2))
        print("TEST  " + "  ".join(f"{k} {v:.4f}" for k, v in test.items() if "@10" in k or "@20" in k))
        return res
