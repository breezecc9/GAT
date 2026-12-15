import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "font.size": 12,
        "axes.unicode_minus": False,
        "grid.color": "#EEEEEE",
        # "axes.spines.right": False,
        # "axes.spines.top": False,
        # "grid.linestyle": "-",
        # "grid.linewidth": 0.8,
        "figure.dpi": 100,
    }
)


def line_chart(df: pd.DataFrame, save_path):
    labels = ["Acc", "F1", "AUC", "Ap", "Prec", "Rec"]
    cols = ["acc", "f1", "auc", "ap", "prec", "rec"]
    x_positions = range(len(df))
    markers = ["o", "s", "^", "v", "D", "*", "+", "p", "h"]
    fig, ax = plt.subplots(figsize=(8, 6))
    min_y = df[cols].min().min() - 0.002
    for i, col in enumerate(cols):
        ax.plot(
            x_positions,
            df[col],
            linewidth=2,
            label=labels[i],
            marker=markers[i % len(markers)],
        )

    if df.columns[0] == "Layers":
        ax.set_title("Dim = 64", fontsize=16, pad=20)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(df[df.columns[0]])
    ax.set_ylim(min_y, 1)

    ax.legend(
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        bbox_to_anchor=(0.5, 1.05),  # x=0.5表示水平居中，y=1.02表示放在图表顶部边缘外
        borderaxespad=0,
    )
    fig.savefig(
        save_path,
        dpi=300,
    )
    plt.close(fig)


def vertical_bar_chart(df: pd.DataFrame, save_path):
    labels = ["Acc", "F1", "AUC", "Ap", "Prec", "Rec"]
    x_positions = np.arange(len(labels))
    index = df.columns[0]
    df = df.set_index(index).drop(columns=["loss"])
    df = df.T
    cols = df.columns
    num_groups = len(df)
    total_width = 1.25
    width = total_width / num_groups

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, col in enumerate(cols):
        offset = (i - (len(cols) - 1) / 2) * width
        ax.bar(x_positions + offset, df[col], width, label=f"{index}={col}")

    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    if index == "LR":
        ax.set_ylim(0, 1)
    elif index == "Batch Size":
        ax.set_ylim(0.93, 1)
    ax.legend(
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        bbox_to_anchor=(0.5, 1.05),  # x=0.5表示水平居中，y=1.02表示放在图表顶部边缘外
        borderaxespad=0,
    )
    fig.savefig(
        save_path,
        dpi=300,
    )
    plt.close(fig)


def loss_chart(df: pd.DataFrame, save_path):
    cols = ["train_loss", "val_loss"]
    labels = ["Train Loss ","Val Loss"]
    fig, ax = plt.subplots(figsize=(8, 6))
    for i in range(len(cols)):
        ax.plot(df["epoch"], df[cols[i]],label = labels[i])
    ax.legend(
        loc="upper right",
        frameon=False,
    )
    fig.savefig(
        save_path,
        dpi=300,
    )
    plt.close(fig)


def draw_chart(file_name: str, type: str):
    input_file = os.path.join("./exdata", f"{file_name}.csv")
    save_dir = os.path.join("./exdata")
    os.makedirs(save_dir, exist_ok=True)
    df = pd.read_csv(input_file)
    if type == "line":
        line_chart(df, os.path.join(save_dir, f"{file_name}.png"))
    elif type == "vertical bar":
        vertical_bar_chart(df, os.path.join(save_dir, f"{file_name}.png"))
    elif type == "loss":
        loss_chart(df,os.path.join(save_dir, f"{file_name}.png"))


if __name__ == "__main__":
    line_task = ["HP-Layer", "HP-NumK"]
    vertical_bar_task = ["HP-LR", "HP-BS"]
    loss_task = ["loss"]
    for task in line_task:
        draw_chart(task, "line")
    for task in vertical_bar_task:
        draw_chart(task, "vertical bar")
    # for task in loss_task:
    #     draw_chart(task, "loss")