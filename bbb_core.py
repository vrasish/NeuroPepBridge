"""
Physicochemical features, illustrative heuristics and the BBB ensemble for PepBridge-AI.
No Streamlit imports. Fixes over the original notebook:
  * Length and pI are always recomputed from the sequence (never trusted from a CSV)
  * similar sequences are grouped so they cannot sit on both sides of the train/test split
  * a Length-only / pI-only baseline is reported, to expose shortcut learning
  * every error is reported with its real message
"""
import io
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
    roc_auc_score, average_precision_score,
)
from sklearn.model_selection import train_test_split, GroupShuffleSplit

import gi_core

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
KD_SCALE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
PKA = {"N_term": 9.69, "C_term": 2.34, "K": 10.53, "R": 12.48, "H": 6.00, "D": 3.86, "E": 4.25, "C": 8.33, "Y": 10.07}


# ----------------------------------------------------------------------------- basics
def clean_sequence(seq):
    return re.sub(r"[^A-Z]", "", str(seq).strip().upper())


def is_valid(seq):
    return len(seq) > 0 and set(seq) <= VALID_AA


def calc_pi(seq):
    def net_charge(ph):
        pos = 1.0 / (1.0 + 10 ** (ph - PKA["N_term"]))
        for aa in "KRH":
            pos += seq.count(aa) / (1.0 + 10 ** (ph - PKA[aa]))
        neg = 1.0 / (1.0 + 10 ** (PKA["C_term"] - ph))
        for aa in "DECY":
            neg += seq.count(aa) / (1.0 + 10 ** (PKA[aa] - ph))
        return pos - neg

    low, high = 0.0, 14.0
    for _ in range(40):
        mid = (low + high) / 2
        if net_charge(mid) > 0:
            low = mid
        else:
            high = mid
    return round((low + high) / 2, 3)


def calc_gravy(seq):
    return round(sum(KD_SCALE[a] for a in seq) / len(seq), 4)


def read_sequences(raw_bytes):
    """Read sequences from a TXT (one per line) or CSV (column containing 'seq', else first column)."""
    text = bytes(raw_bytes).decode("utf-8", errors="ignore")
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return []
    if "," in lines[0]:
        df = pd.read_csv(io.StringIO(text))
        col = next((c for c in df.columns if "seq" in str(c).lower()), df.columns[0])
        vals = df[col].dropna().tolist()
    else:
        vals = lines
        if vals and vals[0].lower() in ("sequence", "sequences", "peptide", "peptides"):
            vals = vals[1:]
    return [clean_sequence(v) for v in vals if clean_sequence(v)]


# ----------------------------------------------------------------------------- physicochemical table + illustrative heuristics
def physchem_table(entries):
    rows = []
    for name, seq in entries:
        pep, tryp, chy = gi_core.cleavage_sites(seq)
        n = len(seq)
        total = pep + tryp + chy
        rows.append({
            "Peptide": name, "Sequence": seq, "Length": n, "pI": calc_pi(seq), "GRAVY_H": calc_gravy(seq),
            "Pepsin_sites": pep, "Trypsin_sites": tryp, "Chymotrypsin_sites": chy,
            "Sites_per_10aa": round(10.0 * total / n, 2),
        })
    return pd.DataFrame(rows)


def add_heuristics(df):
    """Hand-made formulas from the original notebook. NOT fitted to data and NOT validated."""
    out = df.copy()
    L, pi, g = out["Length"], out["pI"], out["GRAVY_H"]
    total = out["Pepsin_sites"] + out["Trypsin_sites"] + out["Chymotrypsin_sites"]
    out["Caco2_proxy"] = (-5.5 + 0.25 * g - 0.04 * np.maximum(0, L - 6)).round(3)
    len_s = np.maximum(0, 1 - np.abs(L - 10) / 30.0)
    pi_s = np.maximum(0, 1 - np.abs(pi - 8.5) / 6.0)
    g_s = np.clip((g + 2.0) / 4.0, 0, 1)
    out["BBB_heuristic_score"] = (0.45 * len_s + 0.30 * pi_s + 0.25 * g_s).round(4)
    nterm = out["Sequence"].str[0].isin(list("GAVILPMST")) * 0.25
    pro = np.minimum(0.25, 0.08 * out["Sequence"].str.count("P"))
    out["Serum_proxy_score"] = np.clip(0.55 + nterm + pro - np.minimum(0.6, 0.08 * total), 0, 1).round(4)
    out["Serum_proxy_class"] = np.where(out["Serum_proxy_score"] >= 0.70, "High", np.where(out["Serum_proxy_score"] >= 0.45, "Moderate", "Low"))
    return out


# ----------------------------------------------------------------------------- similarity grouping (approximate, k-mer based)
def cluster_sequences(seqs, k=3, thr=0.5):
    """
    Greedy grouping: a sequence joins the first earlier group whose representative shares
    >= thr of its k-mers (relative to the smaller k-mer set). Approximate stand-in for CD-HIT.
    """
    def kmers(s):
        return {s[i:i + k] for i in range(max(1, len(s) - k + 1))}

    reps, rep_sets, index = [], [], {}
    groups = np.zeros(len(seqs), dtype=int)
    for i, s in enumerate(seqs):
        ks = kmers(s)
        cand = {}
        for km in ks:
            for r in index.get(km, ()):
                cand[r] = cand.get(r, 0) + 1
        best, best_sim = -1, 0.0
        for r, shared in cand.items():
            sim = shared / max(1, min(len(ks), len(rep_sets[r])))
            if sim > best_sim:
                best, best_sim = r, sim
        if best >= 0 and best_sim >= thr:
            groups[i] = best
        else:
            groups[i] = len(reps)
            reps.append(i)
            rep_sets.append(ks)
            for km in ks:
                index.setdefault(km, []).append(len(reps) - 1)
    return groups


# ----------------------------------------------------------------------------- BBB ensemble
def build_dataset(pos_seqs, neg_seqs):
    pos = [s for s in dict.fromkeys(clean_sequence(s) for s in pos_seqs) if is_valid(s)]
    neg = [s for s in dict.fromkeys(clean_sequence(s) for s in neg_seqs) if is_valid(s)]
    overlap = set(pos) & set(neg)
    neg = [s for s in neg if s not in overlap]
    df = pd.DataFrame({"Sequence": pos + neg, "y": [1] * len(pos) + [0] * len(neg)})
    df["Length"] = df["Sequence"].str.len()
    df["pI"] = df["Sequence"].map(calc_pi)
    return df, len(overlap)


def make_split(df, how, test_size, groups, seed=42):
    idx = np.arange(len(df))
    y = df["y"].values
    if how == "random":
        return train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
    tr = te = None
    for s in range(seed, seed + 60):
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=s).split(idx, y, groups))
        if len(set(y[te])) == 2 and len(set(y[tr])) == 2 and min(y[te].sum(), (1 - y[te]).sum()) >= max(3, int(0.1 * len(te))):
            break
    return tr, te


def train_ensemble(X, y, n_batches=20, trees=160, seed=42):
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = rng.permutation(np.where(y == 0)[0])
    neg_idx = neg_idx[np.argsort(X[neg_idx, 0], kind="stable")]  # sort by Length, then deal out round-robin
    nb = int(min(n_batches, max(1, len(neg_idx) // 5)))
    models = []
    for i in range(nb):
        sel = np.concatenate([pos_idx, neg_idx[i::nb]])
        m = RandomForestClassifier(n_estimators=trees, random_state=seed + i, class_weight="balanced", n_jobs=-1)
        models.append(m.fit(X[sel], y[sel]))
    return models, nb


def ensemble_proba(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


def metrics_dict(y, probs):
    pred = (probs >= 0.5).astype(int)
    two = len(set(y)) == 2
    return {
        "Accuracy": accuracy_score(y, pred),
        "Balanced Accuracy": balanced_accuracy_score(y, pred),
        "F1": f1_score(y, pred, zero_division=0),
        "MCC": matthews_corrcoef(y, pred),
        "AUROC": roc_auc_score(y, probs) if two else np.nan,
        "Average Precision": average_precision_score(y, probs) if two else np.nan,
    }


def baseline_auc(df, tr, te):
    out = {}
    y = df["y"].values
    for label, cols in (("Length only", ["Length"]), ("pI only", ["pI"]), ("Length + pI (one forest)", ["Length", "pI"])):
        rf = RandomForestClassifier(n_estimators=200, random_state=0, class_weight="balanced", n_jobs=-1)
        rf.fit(df.iloc[tr][cols].values, y[tr])
        out[label] = roc_auc_score(y[te], rf.predict_proba(df.iloc[te][cols].values)[:, 1]) if len(set(y[te])) == 2 else np.nan
    return out


def run_bbb_experiment(pos_seqs, neg_seqs, n_batches=20, trees=160, test_size=0.2, seed=42):
    df, n_overlap = build_dataset(pos_seqs, neg_seqs)
    if (df["y"] == 1).sum() < 10 or (df["y"] == 0).sum() < 10:
        raise ValueError("Need at least 10 valid positive and 10 valid negative peptides.")
    groups = cluster_sequences(df["Sequence"].tolist())
    X = df[["Length", "pI"]].values.astype(float)
    y = df["y"].values
    res = {"df": df, "overlap": n_overlap, "n_groups": int(len(set(groups))), "splits": {}}
    for how in ("cluster", "random"):
        tr, te = make_split(df, how, test_size, groups, seed)
        models, nb = train_ensemble(X[tr], y[tr], n_batches, trees, seed)
        probs = ensemble_proba(models, X[te])
        res["splits"][how] = {
            "models": models, "n_batches": nb, "y_test": y[te], "probs": probs, "n_train": len(tr), "n_test": len(te),
            "metrics": metrics_dict(y[te], probs), "baseline": baseline_auc(df, tr, te),
        }
    return res


def predict_bbb(models, peptides_df):
    X = peptides_df[["Length", "pI"]].values.astype(float)
    return ensemble_proba(models, X)


def interpret_bbb(res):
    out = []
    df = res["df"]
    n_pos, n_neg = int((df["y"] == 1).sum()), int((df["y"] == 0).sum())
    out.append(f"Training data: **{n_pos} positive** and **{n_neg} negative** unique peptides (after removing duplicates; {res['overlap']} sequence(s) found in both classes were dropped from the negatives).")
    out.append(f"The sequences fall into about **{res['n_groups']} similarity groups**. Peptides in one group are close relatives, so they must stay on the same side of the train/test split.")
    c, r = res["splits"]["cluster"], res["splits"]["random"]
    ac, ar = c["metrics"]["AUROC"], r["metrics"]["AUROC"]
    out.append(f"AUROC with a **similarity-aware split: {ac:.3f}**; with an ordinary random split: {ar:.3f}.")
    if ar - ac >= 0.05:
        out.append("The random split looks noticeably better. That gap is the effect of near-identical peptides appearing in both train and test, so trust the similarity-aware number.")
    else:
        out.append("The two splits give similar results, so near-duplicates are not inflating the score much.")
    b = c["baseline"]
    best_single = max(b["Length only"], b["pI only"])
    out.append(f"A forest using **Length only** reaches AUROC {b['Length only']:.3f} and **pI only** {b['pI only']:.3f}.")
    if ac - best_single <= 0.03:
        out.append("**Warning:** the ensemble is barely better than one single feature. The model is mostly detecting that positives and negatives differ in length or charge in your files. That is a property of how the datasets were built, not evidence about the blood-brain barrier.")
    elif b["Length only"] >= 0.8:
        out.append("Length alone already separates the classes well, so part of the performance comes from a length difference between the two files.")
    else:
        out.append("The ensemble does better than either single feature, which is encouraging, but with only two features it is still a very simple baseline.")
    if n_neg / max(1, n_pos) < 3:
        out.append(f"Class counts are close ({n_pos} vs {n_neg}). The 20-batch design (all positives + 1/20 of the negatives per model) is meant for far more negatives than positives; consider fewer batches.")
    return out
