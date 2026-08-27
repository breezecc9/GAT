import os.path
from typing import Literal
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from torch_geometric.data import Batch, Data
import time
from collections import defaultdict


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end = time.perf_counter()
        self.elapsed = self.end - self.start


class DrugDataset:
    """Molecule graph store: one ``Data`` per drug.

    Graphs are built from ``raw/drug.csv`` on first access, cached as a plain
    list in ``processed/drug.pt``. Integer indexing returns a single ``Data``;
    tensor indexing returns a collated ``Batch`` (pure list lookups, no PyG
    dataset machinery).
    """

    def __init__(self, root):
        self.root = root
        cache_path = os.path.join(root, "processed", "drug.pt")
        graphs = None
        if os.path.exists(cache_path):
            loaded = torch.load(cache_path, weights_only=False)
            if isinstance(loaded, list):
                graphs = loaded
        if graphs is None:
            print("Processing drug graphs ...")
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            df = pd.read_csv(os.path.join(root, "raw", "drug.csv"))
            graphs = [smiles_to_graph(smile) for smile in df["smile"]]
            torch.save(graphs, cache_path)
        self.graphs = graphs

    def __len__(self):
        return len(self.graphs)

    def to(self, device):
        self.graphs = [g.to(device) for g in self.graphs]
        return self

    def __getitem__(self, idx):
        if isinstance(idx, torch.Tensor):
            return Batch.from_data_list([self.graphs[int(i)] for i in idx.tolist()])
        return self.graphs[idx]


class InteractionDataset(Dataset):
    """Positive + negative pairs pre-generated at split time.

    Reads ``raw/{type}-itc.csv`` (columns drug1, drug2, label) written by
    ``split_data`` and caches the index tensors under
    ``processed/{type}-itc.pt`` on first access.
    """

    def __init__(
        self,
        root,
        type: Literal["train", "val", "test"] = "train",
    ):
        super().__init__()
        cache_path = os.path.join(root, "processed", f"{type}-itc.pt")
        if not os.path.exists(cache_path):
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            df = pd.read_csv(os.path.join(root, "raw", f"{type}-itc.csv"))
            tensors = (
                torch.from_numpy(df["drug1"].to_numpy(dtype=np.int64)).long(),
                torch.from_numpy(df["drug2"].to_numpy(dtype=np.int64)).long(),
                torch.from_numpy(df["label"].to_numpy(dtype=np.int64)).long(),
            )
            torch.save(tensors, cache_path)
        self.d1, self.d2, self.y = torch.load(cache_path, weights_only=False)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.d1[idx], self.d2[idx], self.y[idx]

    def collate_fn(self, batch):
        d1, d2, labels = zip(*batch)
        return torch.stack(d1), torch.stack(d2), torch.stack(labels)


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
    neg_ratio: int = 1,
    seed=42,
):
    base_dir = os.path.join("./split-data", split_type + "-" + str(seed), "raw")
    os.makedirs(base_dir, exist_ok=True)
    _pre_process(base_dir)
    if split_type == "random":
        _sample_neg(base_dir, neg_ratio, seed)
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


def _load_data_statistics(all_pos_tuples):

    print("Loading data statistics ...")
    statistics = {}
    statistics["H_WITH_TR"] = defaultdict(set)
    statistics["T_WITH_HR"] = defaultdict(set)
    statistics["R_COUNT"] = defaultdict(float)
    statistics["H_WITH_R"] = defaultdict(set)
    statistics["T_WITH_R"] = defaultdict(set)

    for h, t, r in all_pos_tuples:
        statistics["H_WITH_TR"][(t, r)].add(h)
        statistics["T_WITH_HR"][(h, r)].add(t)
        statistics["R_COUNT"][r] += 1.0
        statistics["H_WITH_R"][r].add(h)
        statistics["T_WITH_R"][r].add(t)

    print("getting data statistics done!")
    return statistics


def _sample_neg(base_dir, neg_ratio: int = 1, seed=42):
    """Generates neg_ratio negatives per positive, written to ``neg-itc.csv``.

    Vectorized TransH-style sampling: corrupt head or tail with per-relation
    probability, rejecting draws that duplicate an existing positive triple.
    Each row keeps ``src``, the positional index of its anchor positive in
    ``pos-itc.csv``, so the split step can bind it to the same fold.
    """
    n_drugs = len(pd.read_csv(os.path.join(base_dir, "drug.csv")))
    pos = pd.read_csv(os.path.join(base_dir, "pos-itc.csv"))
    ph = pos["drug1"].to_numpy(dtype=np.int64)
    pt = pos["drug2"].to_numpy(dtype=np.int64)
    pr = pos["label"].to_numpy(dtype=np.int64)
    stats = _load_data_statistics(list(zip(ph.tolist(), pt.tolist(), pr.tolist())))
    p_corrupt_head = {
        r: len(stats["T_WITH_R"][r])
        / (len(stats["H_WITH_R"][r]) + len(stats["T_WITH_R"][r]))
        for r in stats["R_COUNT"]
    }
    n_rel = int(pr.max()) + 1

    def code(h, t, r):
        return (h * n_drugs + t) * n_rel + r

    pos_codes = np.unique(code(ph, pt, pr))
    rng = np.random.default_rng(seed)
    h = np.repeat(ph, neg_ratio)
    t = np.repeat(pt, neg_ratio)
    r = np.repeat(pr, neg_ratio)
    rel_max = int(r.max()) + 1 if len(r) else 0
    p_arr = np.full(rel_max, 0.5)
    for ri, pv in p_corrupt_head.items():
        if int(ri) < rel_max:
            p_arr[int(ri)] = pv
    corrupt_head = rng.random(len(h)) < p_arr[r]
    nh = rng.integers(0, n_drugs, size=len(h), dtype=np.int64)
    nt = rng.integers(0, n_drugs, size=len(h), dtype=np.int64)
    nt = np.where(corrupt_head, t, nt)
    nh = np.where(corrupt_head, nh, h)
    for _ in range(64):
        bad = np.isin(code(nh, nt, r), pos_codes)
        m = int(bad.sum())
        if not m:
            break
        cand = rng.integers(0, n_drugs, size=m, dtype=np.int64)
        nh[bad] = np.where(corrupt_head[bad], cand, nh[bad])
        nt[bad] = np.where(~corrupt_head[bad], cand, nt[bad])
    else:
        raise RuntimeError("negative sampling failed to converge")
    src = np.repeat(np.arange(len(ph), dtype=np.int64), neg_ratio)
    pd.DataFrame({"src": src, "drug1": nh, "drug2": nt}).to_csv(
        os.path.join(base_dir, "neg-itc.csv"), index=False
    )


def _split_drugbank_random(base_dir, ratio_tuple, seed):
    itc = pd.read_csv(os.path.join(base_dir, "pos-itc.csv"))
    neg = pd.read_csv(os.path.join(base_dir, "neg-itc.csv"))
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
        neg_part = neg[neg["src"].isin(part.index)][["drug1", "drug2"]].copy()
        neg_part["label"] = 0
        merged = pd.concat([pos_part, neg_part], ignore_index=True)
        merged.to_csv(os.path.join(base_dir, f"{name}-itc.csv"), index=False)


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


__all__ = ["Timer", "split_data"]

if __name__ == "__main__":
    split_data()
