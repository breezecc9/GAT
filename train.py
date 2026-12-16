import csv
import os
import random
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from config import CONFIGS, RunConfig
from model import DDIModel
from process_data import DrugDataset, ItcDataset, Timer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _build_model(cfg: RunConfig, device: torch.device):
    return DDIModel(
        node_dim=cfg.node_dim,
        edge_dim=cfg.edge_dim,
        n_rel=cfg.n_rel,
        d_model=cfg.d_model,
        gat_layers=cfg.gat_layers,
        dp_r=cfg.dp_r,
        heads=cfg.heads,
        num_substructures=cfg.num_substructures,
        w_double_view=cfg.double_view,
        w_ssmi=cfg.ssmi,
    ).to(device)


def _train_one_epoch(
    model,
    train_loader,
    optimizer,
    criterion,
    device,
):
    model.train()
    pin_mem = device.type == "cuda"
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), dtype=torch.long, device=device)
    total_num = 0
    total_batch = len(train_loader)
    print_every = max(1, total_batch // 10)

    for batch_counter, (d1, d2, label, y) in enumerate(train_loader):
        d1 = d1.to(device, non_blocking=pin_mem)
        d2 = d2.to(device, non_blocking=pin_mem)
        label = label.to(device, non_blocking=pin_mem)
        y = y.to(device, non_blocking=pin_mem)

        optimizer.zero_grad()

        logits = model(d1, d2, label)
        loss = criterion(logits, y.float())

        loss.backward()
        optimizer.step()

        with torch.no_grad():
            prob = torch.sigmoid(logits)
            preds = (prob > 0.5).long()
            total_correct.add_((preds == y).sum())
            total_loss.add_(loss.detach())
        total_num += y.numel()

        if (batch_counter + 1) % print_every == 0:
            print(
                f"    step {batch_counter + 1}/{total_batch} "
                f"loss {(total_loss / (batch_counter + 1)).item():.4f} "
                f"acc {(total_correct / total_num).item():.4f}",
                flush=True,
                end="\r",
            )
    avg_loss = total_loss.item() / total_batch
    avg_acc = total_correct.item() / total_num
    return avg_loss, avg_acc


def _evaluate(
    model,
    loader,
    criterion,
    device,
):
    model.eval()
    pin_mem = device.type == "cuda"
    val_loss = 0.0
    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for d1, d2, label, y in loader:
            d1 = d1.to(device, non_blocking=pin_mem)
            d2 = d2.to(device, non_blocking=pin_mem)
            label = label.to(device, non_blocking=pin_mem)
            y = y.to(device, non_blocking=pin_mem)

            logits = model(d1, d2, label)
            loss = criterion(logits, y.float())

            prob = torch.sigmoid(logits)
            preds = (prob > 0.5).long()

            val_loss += loss.item()
            all_probs.append(prob.cpu())
            all_preds.append(preds.cpu())
            all_labels.append(y.cpu())

    all_probs = torch.cat(all_probs, dim=0).numpy()
    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()

    avg_loss = val_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="binary", zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    ap = average_precision_score(all_labels, all_probs)
    prec = precision_score(all_labels, all_preds, average="binary", zero_division=0)
    rec = recall_score(all_labels, all_preds, average="binary", zero_division=0)
    return (avg_loss, acc, f1, auc, ap, prec, rec)


def _train(cfg: RunConfig):
    task_name = cfg.name
    epochs = cfg.epochs
    lr = cfg.lr
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"

    set_seed(cfg.seed)

    input_root = os.path.join("./split-data", cfg.split_type + "-" + str(cfg.seed))
    output_root = os.path.join("./task", task_name)

    model_path = os.path.join(output_root, "model.pt")
    res_path = os.path.join(output_root, "metric.csv")
    os.makedirs(output_root, exist_ok=True)

    drug_set = DrugDataset(input_root)
    train_dataset = ItcDataset(
        input_root,
        "train",
        neg_ratio=cfg.neg_ratio,
        seed=cfg.seed,
        drug_set=drug_set,
        cold=cfg.cold,
        cold_split=cfg.cold_split,
    )
    val_dataset = ItcDataset(
        input_root,
        "val",
        neg_ratio=cfg.neg_ratio,
        seed=cfg.seed,
        drug_set=drug_set,
        cold=cfg.cold,
        cold_split=cfg.cold_split,
    )

    cfg = replace(cfg, n_rel=train_dataset.n_rel)

    model = _build_model(cfg, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00001
    )
    criterion = torch.nn.BCEWithLogitsLoss(reduction="mean")

    train_loader = DataLoader(
        train_dataset,
        collate_fn=train_dataset.collate_fn,
        batch_size=cfg.itc_batch_size,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        collate_fn=val_dataset.collate_fn,
        batch_size=cfg.itc_batch_size,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
        shuffle=False,
    )

    res_columns = [
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "prec",
        "rec",
        "f1",
        "auc",
        "ap",
        "elapsed",
    ]
    res_file = open(res_path, "w", newline="", encoding="utf-8")  # noqa: SIM115
    res_writer = csv.writer(res_file)
    res_writer.writerow(res_columns)
    res_file.flush()

    scenario = f"cold-start-{cfg.cold_split}" if cfg.cold else "warm-start"
    print(
        f"[{task_name}] device={device} workers={cfg.num_workers} "
        f"epochs={epochs} lr={lr} n_rel={cfg.n_rel} "
        f"scenario={scenario}",
        flush=True,
    )
    
    total_timer = 0
    best_val_ap = None
    best_epoch = None

    for epoch in range(epochs):
        current_epoch = epoch + 1
        train_dataset.resample(cfg.seed + current_epoch)

        with Timer() as timer:
            train_loss, train_acc = _train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
            )
            (
                val_loss,
                val_acc,
                val_f1,
                val_auc,
                val_ap,
                val_prec,
                val_rec,
            ) = _evaluate(model, val_loader, criterion, device)
        total_timer += timer.elapsed

        row = [
            current_epoch,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            val_prec,
            val_rec,
            val_f1,
            val_auc,
            val_ap,
            total_timer,
        ]
        res_writer.writerow(row)
        res_file.flush()

        scheduler.step()
        print(
            f"Epoch {current_epoch}/{epochs} | "
            f"loss {train_loss:.4f}/{val_loss:.4f} "
            f"acc {train_acc:.4f}/{val_acc:.4f} | "
            f"auc {val_auc:.4f} ap {val_ap:.4f} f1 {val_f1:.4f} "
            f"prec {val_prec:.4f} rec {val_rec:.4f} | "
            f"{timer.elapsed:.1f}s",
            flush=True,
        )
        if best_val_ap is None or val_ap > best_val_ap + cfg.min_delta:
            best_val_ap = val_ap
            best_epoch = current_epoch
            torch.save(
                {
                    "epoch": current_epoch,
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "val_ap": val_ap,
                },
                model_path,
            )
            print(
                f"    -> best model updated (val ap {val_ap:.4f}, epoch {current_epoch}) "
                f"saved to {model_path}",
                flush=True,
            )

    res_file.flush()
    res_file.close()
    print(
        f"[{task_name}] finished {epochs} epochs, metric saved to {res_path}, "
        f"best val ap={best_val_ap:.4f} at epoch {best_epoch}",
        flush=True,
    )


def _test(cfg: RunConfig):
    task_name = cfg.name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"

    base_dir = os.path.join("./task", task_name)
    best_path = os.path.join(base_dir, "model.pt")
    eval_path = os.path.join(base_dir, "eval.csv")

    if not os.path.exists(best_path):
        print(f"[{task_name}] best_path {best_path} not existed")
        return

    best_model = torch.load(best_path, weights_only=False)
    print(f"[{task_name}] loaded best model from {best_path}", flush=True)

    run_cfg = replace(
        cfg, **{k: v for k, v in best_model["config"].items() if k != "name"}
    )
    root = os.path.join("./split-data", run_cfg.split_type + "-" + str(run_cfg.seed))

    drug_set = DrugDataset(root)
    test_dataset = ItcDataset(
        root,
        "test",
        neg_ratio=run_cfg.neg_ratio,
        seed=run_cfg.seed,
        drug_set=drug_set,
        cold=run_cfg.cold,
        cold_split=run_cfg.cold_split,
    )
    test_loader = DataLoader(
        test_dataset,
        collate_fn=test_dataset.collate_fn,
        batch_size=run_cfg.itc_batch_size,
        num_workers=run_cfg.num_workers,
        pin_memory=pin_mem,
        shuffle=False,
    )
    criterion = torch.nn.BCEWithLogitsLoss(reduction="mean")

    model = _build_model(run_cfg, device)
    print(best_model["config"])
    model.load_state_dict(best_model["model"])

    loss, acc, f1, auc, ap, prec, rec, *_sub = _evaluate(
        model,
        test_loader,
        criterion,
        device,
    )
    print(
        f"[{task_name}] test | loss {loss:.4f} acc {acc:.4f} f1 {f1:.4f} "
        f"auc {auc:.4f} ap {ap:.4f} prec {prec:.4f} rec {rec:.4f}",
        flush=True,
    )
    pd.DataFrame(
        {
            "loss": loss,
            "acc": acc,
            "f1": f1,
            "auc": auc,
            "ap": ap,
            "prec": prec,
            "rec": rec,
        },
        index=[0],
    ).to_csv(eval_path, index=False)
    print(f"[{task_name}] eval data saved to {eval_path}", flush=True)


def run_train(configs: list[str]):
    unknown = [n for n in configs if n not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown config {unknown}; available: {sorted(CONFIGS)}")
    for cfg_name in configs:
        run_cfg = replace(CONFIGS[cfg_name], name=cfg_name)
        print(f"===== run {cfg_name} =====", flush=True)
        _train(run_cfg)
        _test(run_cfg)


def run_test(configs: list[str]):
    unknown = [n for n in configs if n not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown config {unknown}; available: {sorted(CONFIGS)}")
    for cfg_name in configs:
        run_cfg = replace(CONFIGS[cfg_name], name=cfg_name)
        print(f"===== test {cfg_name} =====", flush=True)
        _test(run_cfg)


__all__ = ["run_train", "run_test"]
