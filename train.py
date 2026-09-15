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
from torch_geometric.utils import scatter

from config import CONFIGS, RunConfig
from model import DDIModel
from process_data import DrugDataset, ItcDataset, Timer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _build_model(cfg: RunConfig, device: torch.device):
    if cfg.n_rel is None:
        raise ValueError(
            "cfg.n_rel 未设置：_train 会从 ItcDataset.n_rel 推导，"
            "_test 会从 checkpoint 保存的 config 读取"
        )
    return DDIModel(
        node_dim=cfg.node_dim,
        edge_dim=cfg.edge_dim,
        n_rel=cfg.n_rel,
        d_model=cfg.d_model,
        gat_layers=cfg.gat_layers,
        dp_r=cfg.dp_r,
        heads=cfg.heads,
        num_substructures=cfg.num_substructures,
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

        # 模型已返回 [B]，不要再 squeeze(-1)：batch=1 时会变成 0 维标量，
        # _evaluate 里的 torch.cat 会直接报错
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


def _substructure_stats(tokens):
    """统计 K 个子结构 token 是否被同化（tokens: [B, K, D]）。

    返回 4 个标量张量：
      cos_mean  K 个 token 两两余弦的均值（图内平均），1.0 = 完全同化
      cos_max   最相似那一对的余弦（图内取最大后平均），用于抓"某两个查询被合并"
      dev       ||token_k - mean_k(token)|| / ||mean_k(token)||，0.0 = 完全同化
      rank      归一化有效秩 PR/K ∈ [1/K, 1]，1/K = K 个 token 方向完全相同，
                1.0 = 两两正交（用单位化 token 的余弦 Gram 矩阵算，连续无奇点）
    """
    K = tokens.shape[1]
    if K < 2:  # K=1 时"是否同化"没有定义
        nan = tokens.new_tensor(float("nan"))
        return nan, nan, nan, nan

    t = tokens.float()
    z = torch.nn.functional.normalize(t, dim=-1)
    sim = z @ z.transpose(1, 2)  # [B, K, K]
    eye = torch.eye(K, dtype=torch.bool, device=t.device)

    cos_mean = (sim.sum(dim=(1, 2)) - sim.diagonal(dim1=1, dim2=2).sum(dim=1)) / (
        K * (K - 1)
    )
    cos_max = sim.masked_fill(eye, float("-inf")).amax(dim=(1, 2))

    centered = t - t.mean(dim=1, keepdim=True)
    dev = centered.norm(dim=-1).mean(dim=-1) / t.mean(dim=1).norm(dim=-1).clamp_min(
        1e-12
    )

    tr = sim.diagonal(dim1=1, dim2=2).sum(dim=1)  # 恒等于 K（行已单位化）
    tr2 = (sim @ sim).diagonal(dim1=1, dim2=2).sum(dim=1)
    rank = (tr**2 / tr2.clamp_min(1e-12)) / K

    return cos_mean.mean(), cos_max.mean(), dev.mean(), rank.mean()


def _attention_stats(module, inputs):
    """注意力形态：图内归一化熵 + K 个 query 的 α 列间平均余弦（全向量化）。

    复用 SubstructureTokenizer._normed_and_alpha，保证统计量与真实前向一致；
    α 是在图内对原子归一化的（每个 token 一次凸组合），所以熵也按图归一化。
    单原子图的这两项没有定义，直接排除；若整批都是单原子图则返回 nan。
    """
    nan = float("nan")
    if not hasattr(module, "_normed_and_alpha"):
        return nan, nan

    x_norm, batch = inputs
    with torch.no_grad():
        _, alpha = module._normed_and_alpha(x_norm, batch)  # [N, K]
        K = alpha.shape[1]
        if K < 2:
            return nan, nan

        B = int(batch.max()) + 1
        p = alpha.detach().float().clamp_min(1e-12)
        n_atoms = scatter(
            torch.ones_like(batch, dtype=p.dtype), batch, dim=0, dim_size=B, reduce="sum"
        )
        keep = n_atoms >= 2

        ent = scatter(-(p * p.log()), batch, dim=0, dim_size=B, reduce="sum")
        ent = (ent / n_atoms.clamp_min(2).log().unsqueeze(-1))[keep]  # [B_keep, K]

        col = (
            scatter(p**2, batch, dim=0, dim_size=B, reduce="sum")
            .sqrt()
            .clamp_min(1e-12)
        )  # [B, K] 图内 L2 范数
        z = p / col[batch]
        gram = scatter(
            z.unsqueeze(-1) * z.unsqueeze(-2), batch, dim=0, dim_size=B, reduce="sum"
        )  # [B, K, K]
        off = (
            gram.sum(dim=(1, 2)) - gram.diagonal(dim1=1, dim2=2).sum(-1)
        ) / (K * (K - 1))
        off = off[keep]

    return (
        float(ent.mean()) if ent.numel() else nan,
        float(off.mean()) if off.numel() else nan,
    )


class _SubstructureProbe:
    """挂在 SubstructureTokenizer 上的前向 hook，累计各 batch 的形态指标。

    token 空间的 4 个指标会被 per-token v_w 掩盖（v_w 能独立撑起 token 之间的
    差异），所以额外记录 attention 本身的两个指标：
      att_ent    图内归一化熵，1.0 = 注意力完全均匀（query 没在挑原子）
      att_colcos K 个 query 的 α 列间平均余弦，1.0 = K 个 query 挑的是同一批原子
    """

    def __init__(self, module):
        self.batches = []
        self.handle = (
            module.register_forward_hook(self._hook) if module is not None else None
        )

    def _hook(self, module, inputs, output):
        stats = _substructure_stats(output) + _attention_stats(module, inputs)
        self.batches.append(tuple(float(v) for v in stats))

    def summary(self):
        if not self.batches:
            return (float("nan"),) * 6
        return tuple(
            sum(batch[i] for batch in self.batches) / len(self.batches)
            for i in range(6)
        )

    def close(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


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
    probe = _SubstructureProbe(getattr(model, "st", None))

    try:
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
    finally:
        # 即使中途抛异常也要摘掉 hook，避免后续调用重复累计
        probe.close()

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
    return (avg_loss, acc, f1, auc, ap, prec, rec, *probe.summary())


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

    # 数据集先于模型构建：n_rel（DDI 类型总数）由 pos-itc.csv 决定，rel_emb 需要它
    drug_set = DrugDataset(input_root)
    train_dataset = ItcDataset(
        input_root, "train", neg_ratio=cfg.neg_ratio, seed=cfg.seed, drug_set=drug_set
    )
    val_dataset = ItcDataset(
        input_root, "val", neg_ratio=cfg.neg_ratio, seed=cfg.seed, drug_set=drug_set
    )
    # 写回 cfg，使 n_rel 随 asdict(cfg) 存进 checkpoint，供 _test 重建模型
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
        "sub_cos_mean",
        "sub_cos_max",
        "sub_dev",
        "sub_rank",
        "att_ent",
        "att_colcos",
        "tau",
        "elapsed",
    ]
    res_file = open(res_path, "w", newline="", encoding="utf-8")
    res_writer = csv.writer(res_file)
    res_writer.writerow(res_columns)
    res_file.flush()

    print(
        f"[{task_name}] device={device} workers={cfg.num_workers} "
        f"epochs={epochs} lr={lr} n_rel={cfg.n_rel}",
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
                sub_cos_mean,
                sub_cos_max,
                sub_dev,
                sub_rank,
                att_ent,
                att_colcos,
            ) = _evaluate(model, val_loader, criterion, device)
        total_timer += timer.elapsed

        # 前向里会把 τ clamp 到 [0.02, 20]（见 SubstructureTokenizer.forward）；这里记录
        # 原始可学习值——它贴在边界上就说明温度饱和了。τ 是这套模型现在最关键的旋钮，
        # 之前只能事后从 checkpoint 里读，看不到轨迹。
        _st = getattr(model, "st", None)
        tau = (
            float(torch.exp(_st.log_temp.detach()))
            if _st is not None and hasattr(_st, "log_temp")
            else float("nan")
        )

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
                sub_cos_mean,
                sub_cos_max,
                sub_dev,
                sub_rank,
                att_ent,
                att_colcos,
                tau,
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
            f"sub cos {sub_cos_mean:.4f}/{sub_cos_max:.4f} "
            f"dev {sub_dev:.4f} rank {sub_rank:.4f} | "
            f"att ent {att_ent:.4f} colcos {att_colcos:.4f} | "
            f"tau {tau:.4f} | "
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

    # 用 checkpoint 内保存的配置重建 root/数据集/模型，避免改动 CONFIGS 之后
    # 评测与训练配置错配；name 始终沿用命令行（它决定 ./task/<name>/ 输出目录）。
    run_cfg = replace(
        cfg, **{k: v for k, v in best_model["config"].items() if k != "name"}
    )
    root = os.path.join("./split-data", run_cfg.split_type + "-" + str(run_cfg.seed))

    drug_set = DrugDataset(root)
    test_dataset = ItcDataset(
        root, "test", neg_ratio=run_cfg.neg_ratio, seed=run_cfg.seed, drug_set=drug_set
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


__all__ = ["run_train"]
