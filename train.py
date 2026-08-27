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
from torch_geometric.data import Batch, Data

import config
from config import BaseConfig
from model import AttnGINTFEncoder as Encoder
from model import EarlyStop, PairClassifier
from pretty_printer import PtrColor
from pretty_printer import pt_printer as ptr
from process_data import (
    DrugDataset,
    InteractionDataset,
    Timer,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _train_one_epoch(
    encoder,
    pair_model,
    drug_set,
    itc_loader,
    optimizer,
    criterion,
    device,
):

    encoder.train()
    pair_model.train()

    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), dtype=torch.long, device=device)
    total_num = 0
    total_batch = len(itc_loader)
    print_every = max(1, total_batch // 10)

    for batch_counter, (d1, d2, labels) in enumerate(itc_loader):
        labels = labels.to(device)

        optimizer.zero_grad()

        g1 = drug_set[d1].to(device)
        g2 = drug_set[d2].to(device)
        logits = pair_model(encoder(g1), encoder(g2))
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
            ptr.w_flush(
                "train",
                {
                    "batch": f"{batch_counter}/{total_batch}",
                    "loss": f"{(total_loss / (batch_counter + 1)).item():.5f}",
                    "acc": f"{(total_correct / total_num).item():.5f}",
                    "elapsed": "--",
                },
            )
    avg_loss = total_loss.item() / total_batch
    avg_acc = total_correct.item() / total_num
    return avg_loss, avg_acc


def _encode_all_drugs(encoder, drug_set, device, chunk_size: int = 512):
    """Encode every drug graph once and return per-drug node features ``h``.

    Validation/test don't update the encoder, so caching each drug's node-level
    ``h`` (plus its static edge_index) avoids re-encoding the same molecules on
    every interaction batch while still feeding the pair-aware readout.
    """
    encoder.eval()
    n = len(drug_set)
    idx = torch.arange(n)
    hs: list[torch.Tensor | None] = [None] * n
    with torch.no_grad():
        for i in range(0, n, chunk_size):
            end = min(i + chunk_size, n)
            batch = drug_set[idx[i:end]].to(device)
            out = encoder(batch)
            h, b = out.x, out.batch
            for j, drug_idx in enumerate(range(i, end)):
                hs[drug_idx] = h[b == j]
    return hs


def _rebuild_drug_batch(hs, drug_set, idxs):
    graphs = [
        Data(x=hs[int(i)], edge_index=drug_set.graphs[int(i)].edge_index)
        for i in idxs
    ]
    return Batch.from_data_list(graphs)


def _val_one_epoch(
    encoder,
    pair_model,
    drug_set,
    itc_loader,
    criterion,
    device,
):
    encoder.eval()
    pair_model.eval()

    val_loss = 0.0
    all_probs = []
    all_preds = []
    all_labels = []

    hs = _encode_all_drugs(encoder, drug_set, device)

    with torch.no_grad():
        for d1, d2, labels in itc_loader:
            labels = labels.to(device)

            g1 = _rebuild_drug_batch(hs, drug_set, d1)
            g2 = _rebuild_drug_batch(hs, drug_set, d2)
            logits = pair_model(g1, g2)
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

    avg_loss = val_loss / len(itc_loader)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="binary", zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    ap = average_precision_score(all_labels, all_probs)
    prec = precision_score(all_labels, all_preds, average="binary", zero_division=0)
    rec = recall_score(all_labels, all_preds, average="binary", zero_division=0)
    return (avg_loss, acc, f1, auc, ap, prec, rec)


def _train(
    cfg: type[BaseConfig],
):

    task_name = cfg.__name__
    epochs = cfg.epochs
    lr = cfg.lr
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(cfg.seed)

    ptr.write("name", task_name)
    ptr.write("lr", f"{lr:.7f}/{lr:.7f}")
    ptr.write("state", "waiting", PtrColor.pending)
    ptr.w_flush("device", device)

    input_root = os.path.join("./split-data", cfg.split_type + "-" + str(cfg.seed))
    output_root = os.path.join("./task", task_name)

    model_path = os.path.join(output_root, "model.pt")
    res_path = os.path.join(output_root, "metric.csv")

    os.makedirs(output_root, exist_ok=True)

    drug_set = DrugDataset(input_root)
    drug_set.to(device)
    train_itc = InteractionDataset(input_root, "train")
    val_itc = InteractionDataset(input_root, "val")

    train_loader = DataLoader(
        train_itc,
        collate_fn=train_itc.collate_fn,
        batch_size=cfg.itc_batch_size,
        num_workers=cfg.num_workers,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_itc,
        collate_fn=val_itc.collate_fn,
        batch_size=cfg.itc_batch_size,
        num_workers=cfg.num_workers,
        shuffle=False,
    )

    encoder = Encoder(
        cfg.node_dim,
        cfg.edge_dim,
        cfg.graph_dim,
        cfg.d_model,
        cfg.block_num,
        cfg.dp_r,
        cfg.heads,
    ).to(device)

    pair_model = PairClassifier(cfg.d_model, dp_r=cfg.dp_r).to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(pair_model.parameters()),
        lr=lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00001
    )
    criterion = torch.nn.BCEWithLogitsLoss(reduction="mean")
    early_stop = EarlyStop(patience=cfg.patience, mode="max", min_delta=cfg.min_delta)

    result = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "prec": [],
        "rec": [],
        "f1": [],
        "auc": [],
        "ap": [],
        "elapsed": [],
    }

    total_timer = 0

    for epoch in range(epochs):
        current_epoch = epoch + 1
        ptr.w_flush("epoch", f"{current_epoch}/{epochs}")
        with Timer() as timer:
            ptr.w_flush("state", "training", PtrColor.training)
            train_loss, train_acc = _train_one_epoch(
                encoder,
                pair_model,
                drug_set,
                train_loader,
                optimizer,
                criterion,
                device,
            )
        total_timer += timer.elapsed
        result["train_loss"].append(train_loss)
        result["train_acc"].append(train_acc)
        ptr.write(
            "train",
            {
                "batch": "--",
                "loss": f"{train_loss:.5f}",
                "acc": f"{train_acc:.5f}",
                "elapsed": f"{timer.elapsed:.5f}",
            },
        )
        ptr.w_flush(
            "elapsed",
            f"{total_timer:.5f}",
        )

        with Timer() as timer:
            ptr.w_flush("state", "valdating", PtrColor.validating)

            val_loss, val_acc, val_f1, val_auc, val_ap, val_prec, val_rec = (
                _val_one_epoch(
                    encoder,
                    pair_model,
                    drug_set,
                    val_loader,
                    criterion,
                    device,
                )
            )
        total_timer += timer.elapsed
        result["val_loss"].append(val_loss)
        result["val_acc"].append(val_acc)
        result["f1"].append(val_f1)
        result["auc"].append(val_auc)
        result["ap"].append(val_ap)
        result["prec"].append(val_prec)
        result["rec"].append(val_rec)
        result["elapsed"].append(total_timer)
        ptr.write(
            "val",
            {
                "loss": f"{val_loss:.5f}",
                "acc": f"{val_acc:.5f}",
                "f1": f"{val_f1:.5f}",
                "auc": f"{val_auc:.5f}",
                "ap": f"{val_ap:.5f}",
                "prec": f"{val_prec:.5f}",
                "rec": f"{val_rec:.5f}",
                "elapsed": f"{timer.elapsed:.5f}",
            },
        )
        ptr.write(
            "elapsed",
            f"{total_timer:.5f}",
        )
        ptr.write("state", "waiting", PtrColor.pending)
        scheduler.step()
        is_improved = early_stop(val_ap)
        ptr.w_flush("lr", f"{optimizer.param_groups[0]['lr']:.7f}/{lr:.7f}")
        if is_improved:
            torch.save(
                {
                    "epoch": current_epoch,
                    "encoder": encoder.state_dict(),
                    "pair_model": pair_model.state_dict(),
                },
                model_path,
            )
            ptr.write(
                "early_stop",
                f"{early_stop.counter}/{early_stop.patience}",
                PtrColor.info,
            )
            ptr.write(
                "best",
                {
                    "loss": f"{val_loss:.5f}",
                    "acc": f"{val_acc:.5f}",
                    "f1": f"{val_f1:.5f}",
                    "auc": f"{val_auc:.5f}",
                    "ap": f"{val_ap:.5f}",
                    "prec": f"{val_prec:.5f}",
                    "rec": f"{val_rec:.5f}",
                },
                PtrColor.pending,
            )
            ptr.scl_flush(
                "info",
                f"[Epoch {current_epoch}/{epochs}] new best model saved to {model_path}",
                PtrColor.flag,
            )
        else:
            ptr.scroll(
                "info",
                f"[{current_epoch}/{epochs}] performance not improved",
                PtrColor.warning,
            )
            ptr.w_flush(
                "early_stop",
                f"{early_stop.counter}/{early_stop.patience}",
                PtrColor.warning,
            )

        if early_stop.early_stop:
            ptr.write(
                "early_stop",
                f"{early_stop.counter}/{early_stop.patience}",
                PtrColor.error,
            )
            ptr.scroll(
                "info",
                f"[{current_epoch}/{epochs}] early stopping triggered",
                PtrColor.error,
            )
            ptr.w_flush("state", "done", PtrColor.done)
            break
    pd.DataFrame(result).to_csv(res_path, index=False)
    ptr.scroll(
        "info",
        f"val metric saved to {res_path}",
        PtrColor.flag,
    )
    ptr.scl_flush(
        "info",
        f"{task_name} train already completed",
        PtrColor.notice,
    )


def _test(cfg: type[BaseConfig]):

    task_name = cfg.__name__
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = os.path.join("./split-data", cfg.split_type + "-" + str(cfg.seed))

    base_dir = os.path.join("./task", task_name)
    best_path = os.path.join(base_dir, "model.pt")
    eval_path = os.path.join(base_dir, "eval.csv")

    if not os.path.exists(best_path):
        ptr.scl_flush("info", f"best_path: {best_path} not existed")
        return

    best_model = torch.load(best_path, weights_only=False)
    ptr.scl_flush("info", f"loaded best model from:{best_path}")

    ptr.write("name", task_name)
    ptr.write("state", "test", PtrColor.flag)
    ptr.w_flush("device", device)

    drug_set = DrugDataset(root)
    drug_set.to(device)
    test_itc = InteractionDataset(
        root,
        "test",
    )

    test_loader = DataLoader(
        test_itc,
        collate_fn=test_itc.collate_fn,
        batch_size=cfg.itc_batch_size,
        num_workers=cfg.num_workers,
        shuffle=False,
    )

    encoder = Encoder(
        cfg.node_dim,
        cfg.edge_dim,
        cfg.graph_dim,
        cfg.d_model,
        cfg.block_num,
        cfg.dp_r,
        cfg.heads,
    ).to(device)
    pair_model = PairClassifier(cfg.d_model, cfg.dp_r).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(reduction="mean")

    encoder.load_state_dict(best_model["encoder"])
    pair_model.load_state_dict(best_model["pair_model"])

    loss, acc, f1, auc, ap, prec, rec = _val_one_epoch(
        encoder,
        pair_model,
        drug_set,
        test_loader,
        criterion,
        device,
    )
    ptr.w_flush(
        "test",
        {
            "loss": f"{loss:.5f}",
            "acc": f"{acc:.5f}",
            "f1": f"{f1:.5f}",
            "auc": f"{auc:.5f}",
            "ap": f"{ap:.5f}",
            "prec": f"{prec:.5f}",
            "rec": f"{rec:.5f}",
        },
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
    ptr.scl_flush("info", f"eval data saved to {eval_path}", color=PtrColor.flag)


def run_train(configs: list[str]):
    for cfg in configs:
        _train(getattr(config, cfg))
        _test(getattr(config, cfg))


__all__ = ["run_train"]
