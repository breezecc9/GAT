import os.path
import time
from typing import Literal

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end = time.perf_counter()
        self.elapsed = self.end - self.start


class DrugDataset(Dataset):
    def __init__(self, root):
        cache_path = os.path.join(root, "processed", "drug.pt")
        if not os.path.exists(cache_path):
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            df = pd.read_csv(os.path.join(root, "raw", "drug.csv"))
            data_list = [smiles_to_graph(smile) for smile in df["smile"]]
            torch.save(data_list, cache_path)
        self.drugs = torch.load(cache_path, weights_only=False)
        self._len = len(self.drugs)

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        return self.drugs[idx]


class ItcDataset(Dataset):
    def __init__(
        self,
        root,
        type: Literal["train", "val", "test"],
        drug_set: DrugDataset,
        neg_ratio: int = 1,
        seed: int = 42,
        cold: bool = False,
        cold_split: Literal["s1", "s2"] = "s2",
    ):
        super().__init__()

        if type not in ("train", "val", "test"):
            raise ValueError(f"Invalid dataset type: {type}")

        if cold_split not in ("s1", "s2"):
            raise ValueError(f"Invalid cold_split: {cold_split}")

        if neg_ratio < 0:
            raise ValueError("neg_ratio must be >= 0")

        self.root = root
        self.type = type
        self.neg_ratio = neg_ratio
        self.drug_set = drug_set
        self.n_drug = len(drug_set)
        self.seed = seed

        self.cold = cold
        self.cold_split = cold_split

        # 1. 加载正样本
        self._load_cache()

        # 2. 构建负采样上下文
        if self.cold:
            self._load_drug_split()

        self._build_sampler_context()

        # 3. 初始化负样本
        self.resample(seed)

    # ==================================================
    # 缓存
    # ==================================================

    def _cache_name(self):
        if not self.cold:
            return f"{self.type}.npz"

        if self.type == "train":
            return "train-cold.npz"

        return f"{self.type}-{self.cold_split}.npz"

    def _load_itc(self):
        if not self.cold:
            fname = f"{self.type}-itc.csv"

        elif self.type == "train":
            fname = "train-itc.csv"

        else:
            fname = f"{self.type}-itc-{self.cold_split}.csv"

        path = os.path.join(self.root, "raw", fname)

        df = pd.read_csv(path)

        return (
            df["drug1"].to_numpy(dtype=np.int64),
            df["drug2"].to_numpy(dtype=np.int64),
            df["label"].to_numpy(dtype=np.int64),
        )

    def _save_cache(self):
        cache_path = os.path.join(
            self.root, "processed", self._cache_name()
        )

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)

        drug1, drug2, label = self._load_itc()

        np.savez(
            cache_path,
            drug1=drug1,
            drug2=drug2,
            label=label,
        )

    def _load_cache(self):
        cache_path = os.path.join(
            self.root, "processed", self._cache_name()
        )

        if not os.path.exists(cache_path):
            self._save_cache()

        with np.load(cache_path) as data:
            self.pos_tuple = (
                data["drug1"],
                data["drug2"],
                data["label"],
            )

    # ==================================================
    # 冷启动：药物划分
    # ==================================================

    def _load_drug_split(self):
        path = os.path.join(
            self.root, "raw", "drug2split.csv"
        )

        df = pd.read_csv(path)

        ids = df["id"].to_numpy(dtype=np.int64)
        splits = df["split"].to_numpy()

        if (
            len(ids) != self.n_drug
            or len(np.unique(ids)) != self.n_drug
            or np.any(ids < 0)
            or np.any(ids >= self.n_drug)
        ):
            raise ValueError("Invalid drug2split.csv drug IDs")

        split_of = np.empty(self.n_drug, dtype=object)
        split_of[ids] = splits

        if np.any(~np.isin(split_of, ["train", "val", "test"])):
            raise ValueError("Invalid or missing drug split")

        self.drug_split = split_of

        self.seen_ids = np.where(
            split_of == "train"
        )[0]

        self.unseen_ids = {
            "val": np.where(split_of == "val")[0],
            "test": np.where(split_of == "test")[0],
        }

        if len(self.seen_ids) == 0:
            raise ValueError("No training drugs found")

        if self.type != "train":
            pool = self.unseen_ids[self.type]

            if len(pool) == 0:
                raise ValueError(
                    f"{self.type} split has no unseen drugs"
                )

    # ==================================================
    # Dataset 接口
    # ==================================================

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            self.drug_set[int(self.d1[idx])],
            self.drug_set[int(self.d2[idx])],
            self.label[idx],
            self.y[idx],
        )

    def collate_fn(self, batch):
        d1, d2, label, y = zip(*batch)

        return (
            Batch.from_data_list(d1),  # type: ignore
            Batch.from_data_list(d2),  # type: ignore
            torch.stack(label),
            torch.stack(y),
        )

    # ==================================================
    # 负采样上下文
    # ==================================================

    def _build_sampler_context(self):

        if not self.cold:
            # ------------------------------------------
            # 热启动
            # ------------------------------------------
            pos_df = pd.read_csv(
                os.path.join(self.root, "raw", "pos-itc.csv")
            )

            ph = pos_df["drug1"].to_numpy(dtype=np.int64)
            pt = pos_df["drug2"].to_numpy(dtype=np.int64)
            pr = pos_df["label"].to_numpy(dtype=np.int64)

            self.n_rel = int(pr.max()) + 1
            n_rel = self.n_rel

            unique_rels = np.unique(pr)

            h_count = np.zeros(n_rel, dtype=np.int64)
            t_count = np.zeros(n_rel, dtype=np.int64)

            for r in unique_rels:
                mask = pr == r
                h_count[r] = len(np.unique(ph[mask]))
                t_count[r] = len(np.unique(pt[mask]))

            counts = h_count + t_count

            self.p_arr = np.divide(
                t_count,
                counts,
                out=np.full(n_rel, 0.5),
                where=counts > 0,
            )

            self.pos_codes = np.unique(
                (ph * self.n_drug + pt) * n_rel + pr
            )

        else:
            # ------------------------------------------
            # 冷启动：
            # ------------------------------------------
            ph, pt, pr = self.pos_tuple

            pos_df = pd.read_csv(
                os.path.join(self.root, "raw", "pos-itc.csv")
            )

            all_rel = pos_df["label"].to_numpy(dtype=np.int64)

            self.n_rel = int(all_rel.max()) + 1
            n_rel = self.n_rel

            unique_rels = np.unique(pr)

            h_count = np.zeros(n_rel, dtype=np.int64)
            t_count = np.zeros(n_rel, dtype=np.int64)

            for r in unique_rels:
                mask = pr == r

                h_count[r] = len(np.unique(ph[mask]))
                t_count[r] = len(np.unique(pt[mask]))

            counts = h_count + t_count

            self.p_arr = np.divide(
                t_count,
                counts,
                out=np.full(n_rel, 0.5),
                where=counts > 0,
            )

            self.pos_codes = np.unique(
                (ph * self.n_drug + pt) * n_rel + pr
            )

    # ==================================================
    # 热启动负采样
    # ==================================================

    def _sample_neg_triples_hot(self, seed):

        rng = np.random.default_rng(seed)

        pos_d1, pos_d2, pos_r = self.pos_tuple

        h = np.repeat(pos_d1, self.neg_ratio)
        t = np.repeat(pos_d2, self.neg_ratio)
        r = np.repeat(pos_r, self.neg_ratio)

        n_samples = len(h)

        if n_samples == 0:
            return h, t

        corrupt_head = rng.random(n_samples) < self.p_arr[r]

        nh = rng.integers(
            0, self.n_drug, size=n_samples, dtype=np.int64
        )

        nt = rng.integers(
            0, self.n_drug, size=n_samples, dtype=np.int64
        )

        nt = np.where(corrupt_head, t, nt)
        nh = np.where(corrupt_head, nh, h)

        for _ in range(64):

            neg_codes = (
                (nh * self.n_drug + nt) * self.n_rel + r
            )

            bad = (
                np.isin(neg_codes, self.pos_codes)
                | (nh == nt)
            )

            n_bad = int(bad.sum())

            if n_bad == 0:
                break

            cand = rng.integers(
                0, self.n_drug, size=n_bad, dtype=np.int64
            )

            bad_corrupt = corrupt_head[bad]

            nh[bad] = np.where(
                bad_corrupt, cand, nh[bad]
            )

            nt[bad] = np.where(
                ~bad_corrupt, cand, nt[bad]
            )

        else:
            raise RuntimeError(
                "negative sampling failed to converge"
            )

        return nh, nt

    # ==================================================
    # 冷启动负采样
    # ==================================================

    def _sample_neg_triples_cold(self, seed):

        rng = np.random.default_rng(seed)

        pos_d1, pos_d2, pos_r = self.pos_tuple

        h = np.repeat(pos_d1, self.neg_ratio)
        t = np.repeat(pos_d2, self.neg_ratio)
        r = np.repeat(pos_r, self.neg_ratio)

        n_samples = len(h)

        if n_samples == 0:
            return h, t

        corrupt_head = rng.random(n_samples) < self.p_arr[r]

        # ----------------------------------------------
        # 确定候选药物池
        # ----------------------------------------------

        if self.type == "train":
            pool = self.seen_ids

        else:
            pool = self.unseen_ids[self.type]

        # ----------------------------------------------
        # 初始负采样
        # ----------------------------------------------

        if self.type == "train":
            # train：两端均来自训练药物
            nh = pool[
                rng.integers(0, len(pool), size=n_samples)
            ]

            nt = pool[
                rng.integers(0, len(pool), size=n_samples)
            ]

            nt = np.where(corrupt_head, t, nt)
            nh = np.where(corrupt_head, nh, h)

        elif self.cold_split == "s2":
            # S2：两端均来自未见药物
            nh = pool[
                rng.integers(0, len(pool), size=n_samples)
            ]

            nt = pool[
                rng.integers(0, len(pool), size=n_samples)
            ]

        else:
            # S1：至少一端来自未见药物
            nh = pool[
                rng.integers(0, len(pool), size=n_samples)
            ]

            nt = pool[
                rng.integers(0, len(pool), size=n_samples)
            ]

            nt = np.where(corrupt_head, t, nt)
            nh = np.where(corrupt_head, nh, h)

        # ----------------------------------------------
        # 过滤已知正样本和自环
        # ----------------------------------------------

        for _ in range(64):

            neg_codes = (
                (nh * self.n_drug + nt) * self.n_rel + r
            )

            bad = (
                np.isin(neg_codes, self.pos_codes)
                | (nh == nt)
            )

            n_bad = int(bad.sum())

            if n_bad == 0:
                break

            if self.type == "train":

                cand = pool[
                    rng.integers(0, len(pool), size=n_bad)
                ]

                bc = corrupt_head[bad]

                nh[bad] = np.where(
                    bc, cand, nh[bad]
                )

                nt[bad] = np.where(
                    ~bc, cand, nt[bad]
                )

            elif self.cold_split == "s2":

                cand_h = pool[
                    rng.integers(0, len(pool), size=n_bad)
                ]

                cand_t = pool[
                    rng.integers(0, len(pool), size=n_bad)
                ]

                nh[bad] = cand_h
                nt[bad] = cand_t

            else:

                cand = pool[
                    rng.integers(0, len(pool), size=n_bad)
                ]

                bc = corrupt_head[bad]

                nh[bad] = np.where(
                    bc, cand, nh[bad]
                )

                nt[bad] = np.where(
                    ~bc, cand, nt[bad]
                )

        else:
            raise RuntimeError(
                "negative sampling failed to converge"
            )

        return nh, nt

    # ==================================================
    # 负采样统一入口
    # ==================================================

    def _sample_neg_triples(self, seed):

        if not self.cold:
            return self._sample_neg_triples_hot(seed)

        return self._sample_neg_triples_cold(seed)

    # ==================================================
    # 重采样
    # ==================================================

    def resample(self, seed):

        nh, nt = self._sample_neg_triples(seed)

        pos_d1, pos_d2, pos_r = self.pos_tuple

        self.d1 = torch.from_numpy(
            np.concatenate((pos_d1, nh))
        )

        self.d2 = torch.from_numpy(
            np.concatenate((pos_d2, nt))
        )

        self.label = torch.from_numpy(
            np.concatenate(
                (pos_r, np.repeat(pos_r, self.neg_ratio))
            )
        )

        self.y = torch.from_numpy(
            np.concatenate(
                (
                    np.ones(len(pos_d1), dtype=np.int64),
                    np.zeros(len(nh), dtype=np.int64),
                )
            )
        )


def split_data(
    split_type: Literal["random", "cluster"] = "random",
    ratio_tuple: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed=42,
):
    base_dir = os.path.join("./split-data", split_type + "-" + str(seed), "raw")
    os.makedirs(base_dir, exist_ok=True)
    _pre_process(base_dir)
    if split_type == "random":
        _split_drugbank_random(base_dir, ratio_tuple, seed)
    elif split_type == "cluster":
        _split_drugbank_cluster(base_dir, ratio_tuple, seed)
    else:
        raise TypeError()


def _pre_process(base_dir):
    df = pd.read_csv("./data/drugbank.tab", sep="\t")
    drug1 = df[["ID1", "X1"]].drop_duplicates(keep="first")
    drug2 = df[["ID2", "X2"]].drop_duplicates(keep="first")
    drug1.columns = ["id", "smile"]
    drug2.columns = ["id", "smile"]
    drug = (
        pd.concat([drug1, drug2])
        .drop_duplicates(subset=["id"], keep="first")
        .reset_index(drop=True)
    )

    id_map = {id: idx for idx, id in enumerate(drug["id"])}
    itc = df[["ID1", "ID2", "Y"]].drop_duplicates(keep="first").reset_index(drop=True)
    itc.columns = ["drug1", "drug2", "label"]
    itc["drug1"] = itc["drug1"].map(id_map)
    itc["drug2"] = itc["drug2"].map(id_map)
    itc["label"] = itc["label"] - 1

    drug["smile"].reset_index().rename(columns={"index": "id"}).to_csv(
        os.path.join(base_dir, "drug.csv"),
        index=False,
    )
    itc.to_csv(
        os.path.join(base_dir, "pos-itc.csv"),
        index=False,
    )


def _split_drugbank_random(base_dir, ratio_tuple, seed):
    itc = pd.read_csv(os.path.join(base_dir, "pos-itc.csv"))
    temp, test = train_test_split(
        itc, train_size=1 - ratio_tuple[2], random_state=seed, stratify=itc["label"]
    )
    train, val = train_test_split(
        temp,
        train_size=ratio_tuple[0] / (ratio_tuple[0] + ratio_tuple[1]),
        random_state=seed,
        stratify=temp["label"],
    )
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[["drug1", "drug2", "label"]].to_csv(
            os.path.join(base_dir, f"{name}-itc.csv"), index=False
        )


def _split_drugbank_cluster(base_dir, ratio_tuple, seed):
    drug = pd.read_csv(os.path.join(base_dir, "drug.csv"))
    itc = pd.read_csv(os.path.join(base_dir, "pos-itc.csv"))
    cols = ["drug1", "drug2", "label"]

    rng = np.random.default_rng(seed)
    ids = drug.index.to_numpy(copy=True)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(n * ratio_tuple[0]))
    n_val = int(round(n * ratio_tuple[1]))

    split_of = np.empty(n, dtype=object)
    split_of[ids[:n_train]] = "train"
    split_of[ids[n_train : n_train + n_val]] = "val"
    split_of[ids[n_train + n_val :]] = "test"
    drug2split = dict(zip(drug.index.to_numpy(), split_of))

    itc = itc.copy()
    itc["s1"] = itc["drug1"].map(drug2split)
    itc["s2"] = itc["drug2"].map(drug2split)
    itc = itc[itc["s1"].notna() & itc["s2"].notna()]

    # ---- train：两端都在 train（唯一训练集）----
    itc.loc[(itc["s1"] == "train") & (itc["s2"] == "train"), cols].to_csv(
        os.path.join(base_dir, "train-itc.csv"), index=False
    )

    # ---- val / test：各出 s1（至少一端）和 s2（两端）两份评估集 ----
    for name in ("val", "test"):
        m_s1 = (itc["s1"] == name) | (itc["s2"] == name)
        m_s2 = (itc["s1"] == name) & (itc["s2"] == name)
        itc.loc[m_s1, cols].to_csv(
            os.path.join(base_dir, f"{name}-itc-s1.csv"), index=False
        )
        itc.loc[m_s2, cols].to_csv(
            os.path.join(base_dir, f"{name}-itc-s2.csv"), index=False
        )

    # ---- drug2split.csv ----
    pd.DataFrame({"id": [int(i) for i in drug.index], "split": split_of}).to_csv(
        os.path.join(base_dir, "drug2split.csv"), index=False
    )


ATOMS = [
    "Gd",
    "Ca",
    "Na",
    "Cu",
    "B",
    "Ga",
    "H",
    "Zn",
    "Cl",
    "Hg",
    "Au",
    "C",
    "La",
    "Al",
    "P",
    "Ag",
    "Sr",
    "N",
    "Ra",
    "O",
    "S",
    "Tc",
    "Li",
    "Br",
    "Se",
    "Bi",
    "Ti",
    "Si",
    "As",
    "F",
    "Sb",
    "I",
    "Pt",
    "Co",
    "K",
    "Mg",
    "Fe",
    "Cr",
]


def _one_hot_encoding(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [int(x == s) for s in allowable_set]


def _atom_features(atom, explicit_H=True, use_chirality=False):
    results = (
        _one_hot_encoding(atom.GetSymbol(), ATOMS)
        + _one_hot_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        + _one_hot_encoding(
            atom.GetValence(Chem.rdchem.ValenceType.IMPLICIT), [0, 1, 2, 3, 4, 5, 6]
        )
        + [atom.GetFormalCharge(), atom.GetNumRadicalElectrons()]
        + _one_hot_encoding(
            atom.GetHybridization(),
            [
                Chem.rdchem.HybridizationType.SP,
                Chem.rdchem.HybridizationType.SP2,
                Chem.rdchem.HybridizationType.SP3,
                Chem.rdchem.HybridizationType.SP3D,
                Chem.rdchem.HybridizationType.SP3D2,
            ],
        )
        + [atom.GetIsAromatic()]
    )
    # In case of explicit hydrogen(QM8, QM9), avoid calling `GetTotalNumHs`
    if explicit_H:
        results = results + _one_hot_encoding(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
    return results


def _bond_features(bond):
    bond_type = bond.GetBondType()
    return [
        bond_type == Chem.rdchem.BondType.SINGLE,
        bond_type == Chem.rdchem.BondType.DOUBLE,
        bond_type == Chem.rdchem.BondType.TRIPLE,
        bond_type == Chem.rdchem.BondType.AROMATIC,
        bond.GetIsConjugated(),
        bond.IsInRing(),
    ]


def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)

    # Node features
    x = []
    for atom in mol.GetAtoms():
        x.append(_atom_features(atom))
    x = torch.tensor(x, dtype=torch.float)

    # Edge features
    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bf = _bond_features(bond)

        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_attr.append(bf)
        edge_attr.append(bf)

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fp = gen.GetFingerprint(mol)

    graph_attr = torch.tensor(np.array(fp), dtype=torch.float).unsqueeze(0)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, graph_attr=graph_attr)


if __name__ == "__main__":
    print("---")
    with Timer() as timer:
        _pre_process("./data")
    print(f"{timer.elapsed:.5f}", "秒")
__all__ = ["DrugDataset", "ItcDataset", "Timer", "split_data"]
