import os.path
import time
from collections import defaultdict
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


def load_drug_set(root):
    cache_path = os.path.join(root, "processed", "drug.pt")
    if os.path.exists(cache_path):
        loaded = torch.load(cache_path, weights_only=False)
        if isinstance(loaded, list):
            return loaded
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    df = pd.read_csv(os.path.join(root, "raw", "drug.csv"))
    data_list = [smiles_to_graph(smile) for smile in df["smile"]]
    torch.save(data_list, cache_path)
    return data_list


class ItcDataset(Dataset):
    def __init__(
        self,
        root,
        type: Literal["train", "val", "test"] = "train",
        neg_ratio: int = 1,
        seed: int = 42,
        drug_set=None,
    ):
        super().__init__()
        self.root = root
        self.type = type
        self.neg_ratio = neg_ratio
        self.drug_set = drug_set if drug_set is not None else load_drug_set(root)
        self.n_drugs = len(self.drug_set)

        if type == "train":
            self._load_train_pos()
            self._build_sampler()
            # 读取 train 时不进行负采样，由训练流程在每次 epoch 前调用 resample
            self.d1 = self.ph
            self.d2 = self.pt
            self.y = torch.ones(len(self.ph), dtype=torch.long)
        else:
            self._load_eval_sample(seed)

    def _read_itc(self, split):
        df = pd.read_csv(os.path.join(self.root, "raw", f"{split}-itc.csv"))
        return (
            torch.from_numpy(df["drug1"].to_numpy(dtype=np.int64).copy()).long(),
            torch.from_numpy(df["drug2"].to_numpy(dtype=np.int64).copy()).long(),
            torch.from_numpy(df["label"].to_numpy(dtype=np.int64).copy()).long(),
        )

    def _load_train_pos(self):
        cache_path = os.path.join(self.root, "processed", "train-pos.pt")
        if os.path.exists(cache_path):
            self.ph, self.pt, self.pr = torch.load(cache_path, weights_only=False)
        else:
            self.ph, self.pt, self.pr = self._read_itc("train")
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            torch.save((self.ph, self.pt, self.pr), cache_path)
        self.n_pos = len(self.ph)

    def _build_sampler(self):
        pos_df = pd.read_csv(os.path.join(self.root, "raw", "pos-itc.csv"))
        fph = pos_df["drug1"].to_numpy(dtype=np.int64)
        fpt = pos_df["drug2"].to_numpy(dtype=np.int64)
        fpr = pos_df["label"].to_numpy(dtype=np.int64)
        (
            self.p_corrupt_head,
            self.n_rel,
            self.pos_codes,
        ) = _build_sampler_context(fph, fpt, fpr, self.n_drugs)

    def resample(self, seed):
        nh, nt = _sample_neg_triples(
            self.ph.numpy(),
            self.pt.numpy(),
            self.pr.numpy(),
            self.n_drugs,
            self.pos_codes,
            self.p_corrupt_head,
            self.n_rel,
            self.neg_ratio,
            seed,
        )
        self.d1 = torch.cat([self.ph, torch.from_numpy(nh).long()])
        self.d2 = torch.cat([self.pt, torch.from_numpy(nt).long()])
        self.y = torch.cat(
            [
                torch.ones(len(self.ph), dtype=torch.long),
                torch.zeros(len(nh), dtype=torch.long),
            ]
        )

    def _load_eval_sample(self, seed):
        cache_path = os.path.join(self.root, "processed", f"{self.type}-itc.pt")
        if os.path.exists(cache_path):
            payload = torch.load(cache_path, weights_only=False)
            if len(payload) == 4:
                n_pos, d1, d2, y = payload
                if len(d1) == n_pos * (1 + self.neg_ratio):
                    self.d1, self.d2, self.y = d1, d2, y
                    self.n_pos = n_pos
                    return
        # val/test 初始化时即负采样并固定，缓存正样本与首次初始化时的负样本
        self.ph, self.pt, self.pr = self._read_itc(self.type)
        self._build_sampler()
        self.resample(seed)
        self.n_pos = len(self.ph)
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save((self.n_pos, self.d1, self.d2, self.y), cache_path)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            self.drug_set[int(self.d1[idx])],
            self.drug_set[int(self.d2[idx])],
            self.y[idx],
        )

    def collate_fn(self, batch):
        d1, d2, labels = zip(*batch)
        return (
            Batch.from_data_list(d1),
            Batch.from_data_list(d2),
            torch.stack(labels),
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
        .drop_duplicates(subset=["id", "smile"], keep="first")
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


def _build_sampler_context(ph, pt, pr, n_drugs):
    n_rel = int(pr.max()) + 1 if len(pr) else 0
    h_with_r = defaultdict(set)
    t_with_r = defaultdict(set)
    for h, t, r in zip(ph.tolist(), pt.tolist(), pr.tolist()):
        h_with_r[r].add(h)
        t_with_r[r].add(t)
    p_corrupt_head = {
        r: len(t_with_r[r]) / (len(h_with_r[r]) + len(t_with_r[r]))
        for r in h_with_r.keys() | t_with_r.keys()
    }
    pos_codes = np.unique((ph * n_drugs + pt) * n_rel + pr)
    return p_corrupt_head, n_rel, pos_codes


def _sample_neg_triples(ph, pt, pr, n_drugs, pos_codes, p_corrupt_head, n_rel, neg_ratio, seed):
    rng = np.random.default_rng(seed)
    h = np.repeat(ph, neg_ratio)
    t = np.repeat(pt, neg_ratio)
    r = np.repeat(pr, neg_ratio)
    p_arr = np.full(n_rel, 0.5)
    for ri, pv in p_corrupt_head.items():
        if int(ri) < n_rel:
            p_arr[int(ri)] = pv
    corrupt_head = rng.random(len(h)) < p_arr[r]
    nh = rng.integers(0, n_drugs, size=len(h), dtype=np.int64)
    nt = rng.integers(0, n_drugs, size=len(h), dtype=np.int64)
    nt = np.where(corrupt_head, t, nt)
    nh = np.where(corrupt_head, nh, h)
    for _ in range(64):
        bad = np.isin((nh * n_drugs + nt) * n_rel + r, pos_codes)
        m = int(bad.sum())
        if not m:
            break
        cand = rng.integers(0, n_drugs, size=m, dtype=np.int64)
        nh[bad] = np.where(corrupt_head[bad], cand, nh[bad])
        nt[bad] = np.where(~corrupt_head[bad], cand, nt[bad])
    else:
        raise RuntimeError("negative sampling failed to converge")
    return nh, nt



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
        pos_part = part[["drug1", "drug2"]].copy()
        pos_part["label"] = 1
        part[["drug1", "drug2", "label"]].to_csv(
                os.path.join(base_dir, f"{name}-itc.csv"), index=False
            )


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
    if use_chirality:
        try:
            results = (
                results
                + _one_hot_encoding(atom.GetProp("_CIPCode"), ["R", "S"])
                + [atom.HasProp("_ChiralityPossible")]
            )
        except:
            results = results + [False, False] + [atom.HasProp("_ChiralityPossible")]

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


__all__ = ["ItcDataset", "Timer", "load_drug_set", "split_data"]
