import csv
import os
import random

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

import config
from config import BaseConfig
from model import DDIModel
from process_data import ItcDataset, Timer, load_drug_set


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _train_one_epoch(
    model,
    train_loader,
    optimizer,
    criterion,
    device,
):
    model.train()

    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), dtype=torch.long, device=device)
    total_num = 0
    total_batch = len(train_loader)
    print_every = max(1, total_batch // 10)

    for batch_counter, (d1, d2, labels) in enumerate(train_loader):
        d1 = d1.to(device, non_blocking=True)
        d2 = d2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        logits = model(d1, d2)
        logits = logits.squeeze(-1)
        loss = criterion(logits, labels.float())
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            prob = torch.sigmoid(logits)
            preds = (prob > 0.5).long()
            total_correct.add_((preds == labels).sum())
            total_loss.add_(loss.detach())
        total_num += labels.numel()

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

    val_loss = 0.0
    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for g1, g2, labels in loader:
            g1 = g1.to(device, non_blocking=True)
            g2 = g2.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(g1, g2)
            logits = logits.squeeze(-1)
            loss = criterion(logits, labels.float())

            prob = torch.sigmoid(logits)
            preds = (prob > 0.5).long()

            val_loss += loss.item()
            all_probs.append(prob.cpu())
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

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
    return avg_loss, acc, f1, auc, ap, prec, rec


def _train(cfg: type[BaseConfig]):
    task_name = cfg.__name__
    epochs = cfg.epochs
    lr = cfg.lr
    device = "cuda" if torch.cuda.is_available() else "cpu"

    set_seed(cfg.seed)

    input_root = os.path.join("./split-data", cfg.split_type + "-" + str(cfg.seed))
    output_root = os.path.join("./task", task_name)
    model_path = os.path.join(output_root, "model.pt")
    res_path = os.path.join(output_root, "metric.csv")
    os.makedirs(output_root, exist_ok=True)

    model = DDIModel(
        cfg.node_dim,
        cfg.edge_dim,
        cfg.d_model,
        cfg.block_num,
        cfg.dp_r,
        cfg.heads,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00001
    )
    criterion = torch.nn.BCEWithLogitsLoss(reduction="mean")

    drug_set = load_drug_set(input_root)
    train_dataset = ItcDataset(
        input_root, "train", neg_ratio=cfg.neg_ratio, seed=cfg.seed, drug_set=drug_set
    )
    val_dataset = ItcDataset(
        input_root, "val", neg_ratio=cfg.neg_ratio, seed=cfg.seed, drug_set=drug_set
    )
    val_loader = DataLoader(
        val_dataset,
        collate_fn=val_dataset.collate_fn,
        batch_size=cfg.itc_batch_size,
        num_workers=cfg.num_workers,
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
    res_file = open(res_path, "w", newline="", encoding="utf-8")
    res_writer = csv.writer(res_file)
    res_writer.writerow(res_columns)
    res_file.flush()

    print(
        f"[{task_name}] device={device} workers={cfg.num_workers} "
        f"train_pairs={train_dataset.n_pos * (1 + cfg.neg_ratio)} "
        f"train_pos={train_dataset.n_pos} "
        f"val_pairs={len(val_dataset)} epochs={epochs} lr={lr}",
        flush=True,
    )
    total_timer = 0
    best_val_ap = None
    best_epoch = None

    for epoch in range(epochs):
        current_epoch = epoch + 1
        train_dataset.resample(cfg.seed + current_epoch)
        train_loader = DataLoader(
            train_dataset,
            collate_fn=train_dataset.collate_fn,
            batch_size=cfg.itc_batch_size,
            num_workers=cfg.num_workers,
            shuffle=True,
        )

        with Timer() as timer:
            train_loss, train_acc = _train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
            )
            val_loss, val_acc, val_f1, val_auc, val_ap, val_prec, val_rec = _evaluate(
                model, val_loader, criterion, device
            )
        total_timer += timer.elapsed

        res_writer.writerow(
            [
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
        )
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


def _test(cfg: type[BaseConfig]):
    task_name = cfg.__name__
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = os.path.join("./split-data", cfg.split_type + "-" + str(cfg.seed))

    base_dir = os.path.join("./task", task_name)
    best_path = os.path.join(base_dir, "model.pt")
    eval_path = os.path.join(base_dir, "eval.csv")

    if not os.path.exists(best_path):
        print(f"[{task_name}] best_path {best_path} not existed")
        return

    best_model = torch.load(best_path, weights_only=False)
    print(f"[{task_name}] loaded best model from {best_path}", flush=True)

    drug_set = load_drug_set(root)
    test_dataset = ItcDataset(
        root, "test", neg_ratio=cfg.neg_ratio, seed=cfg.seed, drug_set=drug_set
    )
    test_loader = DataLoader(
        test_dataset,
        collate_fn=test_dataset.collate_fn,
        batch_size=cfg.itc_batch_size,
        num_workers=cfg.num_workers,
        shuffle=False,
    )
    criterion = torch.nn.BCEWithLogitsLoss(reduction="mean")

    model = DDIModel(
        cfg.node_dim,
        cfg.edge_dim,
        cfg.d_model,
        cfg.block_num,
        cfg.dp_r,
        cfg.heads,
    ).to(device)
    model.load_state_dict(best_model["model"])

    loss, acc, f1, auc, ap, prec, rec = _evaluate(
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
    for cfg_name in configs:
        print(f"===== run {cfg_name} =====", flush=True)
        _train(getattr(config, cfg_name))
        _test(getattr(config, cfg_name))


__all__ = ["run_train"]
