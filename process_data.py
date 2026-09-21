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
    ):
        super().__init__()
        self.root = root
        self.type = type
        self.neg_ratio = neg_ratio
        self.drug_set = drug_set
        self.n_drug = len(drug_set)
        self.seed = seed

        self._load_cache()
        self._build_sampler_context()
        self.resample(seed)

    def _load_itc(self):
        df = pd.read_csv(os.path.join(self.root, "raw", f"{self.type}-itc.csv"))
        return (
            df["drug1"].to_numpy(dtype=np.int64),
            df["drug2"].to_numpy(dtype=np.int64),
            df["label"].to_numpy(dtype=np.int64),
        )

    def _save_cache(self):
        cache_path = os.path.join(self.root, "processed", f"{self.type}.npz")
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        drug1, drug2, label = self._load_itc()
        np.savez(cache_path, drug1=drug1, drug2=drug2, label=label)

    def _load_cache(self):
        cache_path = os.path.join(self.root, "processed", f"{self.type}.npz")
        if not os.path.exists(cache_path):
            self._save_cache()
        with np.load(cache_path) as data:
            self.pos_tuple = (data["drug1"], data["drug2"], data["label"])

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

    def _build_sampler_context(self):
        pos_df = pd.read_csv(os.path.join(self.root, "raw", "pos-itc.csv"))
        ph = pos_df["drug1"].to_numpy(dtype=np.int64)
        pt = pos_df["drug2"].to_numpy(dtype=np.int64)
        pr = pos_df["label"].to_numpy(dtype=np.int64)

        self.n_rel = int(pr.max()) + 1
        n_rel = self.n_rel
        unique_rels = np.unique(pr)

        # if self.type == "train":
        #     ph, pt, pr = self.pos_tuple

        h_count = np.zeros(n_rel, dtype=np.int64)
        t_count = np.zeros(n_rel, dtype=np.int64)
        for r in unique_rels:
            mask = pr == r
            h_count[r] = len(np.unique(ph[mask]))
            t_count[r] = len(np.unique(pt[mask]))

        counts = h_count + t_count
        self.p_arr = np.divide(
            t_count, counts, out=np.full(n_rel, 0.5), where=counts > 0
        )

        self.pos_codes = np.unique((ph * self.n_drug + pt) * n_rel + pr)

    def _sample_neg_triples(self, seed):

        rng = np.random.default_rng(seed)
        pos_d1, pos_d2, pos_r = self.pos_tuple
        h = np.repeat(pos_d1, self.neg_ratio)
        t = np.repeat(pos_d2, self.neg_ratio)
        r = np.repeat(pos_r, self.neg_ratio)

        n_samples = len(h)
        if n_samples == 0:
            return h, t

        # 随机决定破坏头或尾
        corrupt_head = rng.random(n_samples) < self.p_arr[r]
        nh = rng.integers(0, self.n_drug, size=n_samples, dtype=np.int64)
        nt = rng.integers(0, self.n_drug, size=n_samples, dtype=np.int64)
        nt = np.where(corrupt_head, t, nt)
        nh = np.where(corrupt_head, nh, h)

        for _ in range(64):
            neg_codes = (nh * self.n_drug + nt) * self.n_rel + r
            bad = np.isin(neg_codes, self.pos_codes) | (nh == nt)
            n_bad = int(bad.sum())

            if n_bad == 0:
                break

            cand = rng.integers(0, self.n_drug, size=n_bad, dtype=np.int64)
            bad_corrupt = corrupt_head[bad]
            nh[bad] = np.where(bad_corrupt, cand, nh[bad])
            nt[bad] = np.where(~bad_corrupt, cand, nt[bad])
        else:
            raise RuntimeError("negative sampling failed to converge")

        return nh, nt

    def resample(self, seed):
        nh, nt = self._sample_neg_triples(seed)
        pos_d1, pos_d2, pos_r = self.pos_tuple
        self.d1 = torch.from_numpy(np.concatenate((pos_d1, nh)))
        self.d2 = torch.from_numpy(np.concatenate((pos_d2, nt)))
        self.label = torch.from_numpy(
            np.concatenate((pos_r, np.repeat(pos_r, self.neg_ratio)))
        )
        self.y = torch.from_numpy(
            np.concatenate(
                (
                    np.ones(len(pos_d1), dtype=np.int64),
                    np.zeros(len(nh), dtype=np.int64),
                )
            )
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
    split_type: Literal["random", "s1","s2"] = "random",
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

# def _split_drugbank_s1(base_dir, ratio_tuple, seed):
#     rng = np.random.default_rng(seed)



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


if __name__ == "__main__":
    print("---")
    with Timer() as timer:
        _pre_process("./data")
    print(f"{timer.elapsed:.5f}", "秒")
__all__ = ["DrugDataset", "ItcDataset", "Timer", "split_data"]
