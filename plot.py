import os
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "grid.color": "#EEEEEE",
        "grid.linestyle": "-",
        "grid.linewidth": 0.8,
        "figure.dpi": 100,
    }
)


def heatmap(cm: pd.DataFrame, save_dir):
    cm_np = cm.values
    cm_normal = cm_np.astype("float") / cm_np.sum(axis=1, keepdims=True)

    plt.figure(figsize=(20, 18))
    plt.imshow(cm_normal, cmap="Blues", aspect="auto", interpolation="nearest")
    plt.colorbar(label="Count")
    plt.title("Confusion Matrix (86 classes)")
    plt.xlabel("Predicted")
    plt.ylabel("True")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "cm.png"), dpi=150)
    plt.clf()


def loss_chart(df: pd.DataFrame, save_dir):
    fig, ax = plt.subplots(figsize=(10, 7))

    ax.plot(
        df.index + 1, df["train_loss"], color="#165DFF", linewidth=2, label="Train Loss"
    )
    ax.plot(
        df.index + 1, df["val_loss"], color="#FF7D00", linewidth=2, label="Val Loss"
    )

    ax.set_title("训练 & 验证Loss变化曲线", fontsize=16, pad=20)

    ax.set_xlabel("Epoch", fontsize=14, labelpad=10)
    ax.set_ylabel("Loss", fontsize=14, labelpad=10)

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 0.6)
    ax.grid(axis="x")
    ax.grid(axis="y")

    ax.legend(frameon=False, loc="upper right", fontsize=12)

    fig.tight_layout()

    fig.savefig(
        os.path.join(save_dir, "loss.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def ap_chart(df: pd.DataFrame, save_dir):
    fig, ax = plt.subplots(figsize=(10, 7))

    ax.plot(df.index + 1, df["ap"], color="#165DFF", linewidth=2, label="Val AUC")

    ax.set_title("验证AP变化曲线", fontsize=16, pad=20)

    ax.set_xlabel("Epoch", fontsize=14, labelpad=10)
    ax.set_ylabel("AP", fontsize=14, labelpad=10)

    ax.set_xlim(0, 100)
    ax.set_ylim(0.5, 1.0)
    ax.grid(axis="x")
    ax.grid(axis="y")

    ax.legend(frameon=False, loc="lower right", fontsize=12)

    fig.tight_layout()

    fig.savefig(
        os.path.join(save_dir, "ap.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def prec_and_rec_chart(df: pd.DataFrame, save_dir):
    fig, ax = plt.subplots(figsize=(10, 7))

    ax.plot(df.index + 1, df["prec"], color="#165DFF", linewidth=2, label="Prec")
    ax.plot(df.index + 1, df["rec"], color="#FF7D00", linewidth=2, label="Rec")

    ax.set_title("Prec | Rec变化曲线", fontsize=16, pad=20)

    ax.set_xlabel("Epoch", fontsize=14, labelpad=10)
    ax.set_ylabel("Prec | Rec ", fontsize=14, labelpad=10)

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.grid(axis="x")
    ax.grid(axis="y")

    ax.legend(frameon=False, loc="upper right", fontsize=12)

    fig.tight_layout()

    fig.savefig(
        os.path.join(save_dir, "pr.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def draw_chart(file_name: str):
    save_dir = os.path.join("./task", file_name, "graph")
    os.makedirs(save_dir, exist_ok=True)
    df = pd.read_csv(f"./task/{file_name}/metric.csv")
    loss_chart(df[["train_loss", "val_loss"]], save_dir)
    ap_chart(df[["ap"]], save_dir)
    prec_and_rec_chart(df[["prec", "rec"]], save_dir)


if __name__ == "__main__":
    task_names =  [
    "ModernFFN_BN1_EP100",
    "ModernFFN_BN3_EP100",
    "ModernFFN_BN5_EP100",
    "ClassicFFN_BN1_EP100",
    "ClassicFFN_BN3_EP100",
    "ClassicFFN_BN5_EP100",
]
    for task in task_names:
        draw_chart(task)
