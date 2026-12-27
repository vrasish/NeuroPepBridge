"""
Core logic for the GI-stability (SGF / SIF) peptide predictor.

No Streamlit imports here, so this file can be tested on its own.
RDKit is imported lazily inside the functions that need it.

Method follows Wang et al. 2023, Int. J. Pharm. 634:122643:
  peptide -> isomeric SMILES -> RDKit descriptors -> classifier
  SGF : kNN (k=1) on 6 descriptors
  SIF : XGBoost on 17 descriptors
Labels: Stable / Partly Stable / Not Stable
"""
import os
import re
import pickle
import warnings

import numpy as np
import pandas as pd

# Descriptor sets used by the authors' final models (from lib/pred_util.py in their repo)
SGF_FEATURES = ["ExactMolWt", "NumHAcceptors", "NumHDonors", "MolLogP", "TPSA", "NumRotatableBonds"]
SIF_FEATURES = [
    "MinAbsEStateIndex", "qed", "MinPartialCharge", "Chi1v", "PEOE_VSA8", "SMR_VSA10", "SMR_VSA4",
    "SMR_VSA6", "SlogP_VSA3", "EState_VSA10", "EState_VSA2", "EState_VSA6", "EState_VSA8",
    "EState_VSA9", "VSA_EState1", "VSA_EState4", "VSA_EState8",
]
ENV_SETTINGS = {
    "SGF": {"env_name": "Gastric", "features": SGF_FEATURES},
    "SIF": {"env_name": "Intestinal", "features": SIF_FEATURES},
}
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


# --------------------------------------------------------------------------- input parsing
def parse_peptide_text(text, mode="sequence"):
    """
    Return a list of (name, value) tuples.
    Accepted layouts:
      - one value per line                        ->  names are Peptide_1, Peptide_2 ...
      - 'name,value' / 'name<TAB>value' / 'name;value'
      - 'name value' (sequence mode only; last token is the sequence)
      - FASTA (sequence mode only)
    Lines starting with '#' and blank lines are ignored.
    """
    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if l and not l.startswith("#")]
    out = []

    if mode == "sequence" and lines and lines[0].startswith(">"):
        name, buf = None, []
        for l in lines:
            if l.startswith(">"):
                if name is not None:
                    out.append((name, "".join(buf)))
                name = l[1:].strip() or f"Peptide_{len(out) + 1}"
                buf = []
            else:
                buf.append(l)
        if name is not None:
            out.append((name, "".join(buf)))
    else:
        for l in lines:
            parts = [p.strip() for p in re.split(r"[,\t;]", l, maxsplit=1)]
            if len(parts) == 2 and parts[0] and parts[1]:
                name, val = parts
            elif mode == "sequence" and len(l.split()) > 1:
                toks = l.split()
                name, val = " ".join(toks[:-1]), toks[-1]
            else:
                name, val = f"Peptide_{len(out) + 1}", parts[0]
            out.append((name, val))

    cleaned = []
    for name, val in out:
        if mode == "sequence":
            val = re.sub(r"\s+", "", val).upper()
        cleaned.append((name, val))
    return cleaned


# --------------------------------------------------------------------------- chemistry
def build_mol(value, mode="sequence"):
    """Return (mol, error_message). error_message is '' when OK."""
    from rdkit import Chem

    if mode == "sequence":
        if not value:
            return None, "empty sequence"
        bad = sorted(set(value) - STANDARD_AA)
        if bad:
            return None, "non-standard letters: " + ",".join(bad) + " (use SMILES mode for modified peptides)"
        mol = Chem.MolFromSequence(value)
    else:
        mol = Chem.MolFromSmiles(value)
    if mol is None:
        return None, "could not be parsed"
    return mol, ""


def compute_features(mol, names):
    from rdkit.Chem import Descriptors

    table = dict(Descriptors.descList)
    missing = [n for n in names if n not in table]
    if missing:
        raise KeyError("This RDKit version lacks descriptors: " + ", ".join(missing))
    return {n: float(table[n](mol)) for n in names}


def smiles_of(mol):
    from rdkit import Chem

    return Chem.MolToSmiles(mol, isomericSmiles=True)


# --------------------------------------------------------------------------- simple cleavage-site counts (NOT from the paper)
def cleavage_sites(seq):
    """Very simplified protease-site counts on a plain sequence (internal bonds only)."""
    body = seq[:-1]
    nxt = seq[1:]
    pepsin = sum(1 for a, b in zip(body, nxt) if a in "FLWY" and b != "P")
    trypsin = sum(1 for a, b in zip(body, nxt) if a in "KR" and b != "P")
    chymo = sum(1 for a, b in zip(body, nxt) if a in "FYW" and b != "P")
    return pepsin, trypsin, chymo


# --------------------------------------------------------------------------- training data
def _clean_col(c):
    # Columns in the shared CSV look like "('MaxEStateIndex', <function ... at 0x...>)"
    c = str(c)
    return c.split("'")[1] if c.startswith("(") and "'" in c else c


def load_dataset(path_or_buffer):
    df = pd.read_csv(path_or_buffer)
    df.columns = [_clean_col(c) for c in df.columns]
    need = {"Env", "Stability", "Mw"} | set(SGF_FEATURES) | set(SIF_FEATURES)
    missing = sorted(need - set(df.columns))
    if missing:
        raise ValueError("The CSV is missing columns: " + ", ".join(missing))
    df["Stability"] = df["Stability"].astype(str).str.strip()
    df["Env"] = df["Env"].astype(str).str.strip()
    return df


# --------------------------------------------------------------------------- engine 1: the authors' pickled models
def paper_predict(model, X, env_name):
    env = np.array([env_name] * len(X)).reshape(-1, 1)
    e = model["GI_encoder"].transform(env)
    xs = model["feature_scaler"].transform(np.asarray(X, dtype=float))
    y = model["clf"].predict(np.concatenate([e, xs], axis=1))
    y = np.asarray(y).reshape(-1, 1)
    return model["Label_encoder"].inverse_transform(y).ravel()


def load_paper_models(model_dir):
    """Try to load model/SGF_model and model/SIF_model from the authors' repo. Returns (engine, message)."""
    sgf_path = os.path.join(model_dir, "SGF_model")
    sif_path = os.path.join(model_dir, "SIF_model")
    if not (os.path.exists(sgf_path) and os.path.exists(sif_path)):
        return None, "No model/ folder with SGF_model and SIF_model next to app.py."
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(sgf_path, "rb") as f:
                m_sgf = pickle.load(f)
            with open(sif_path, "rb") as f:
                m_sif = pickle.load(f)
            paper_predict(m_sgf, np.zeros((1, len(SGF_FEATURES))), "Gastric")
            paper_predict(m_sif, np.zeros((1, len(SIF_FEATURES))), "Intestinal")
    except Exception as e:  # old pickles often fail on new scikit-learn / xgboost
        return None, f"Could not load the authors' pickled models ({type(e).__name__}: {str(e)[:150]})."

    models = {"SGF": m_sgf, "SIF": m_sif}

    def predict(env_key, X):
        return paper_predict(models[env_key], X, ENV_SETTINGS[env_key]["env_name"])

    return {"name": "Authors' pretrained models (exact)", "predict": predict, "cv": None}, "Loaded."


# --------------------------------------------------------------------------- engine 2: retrain on the 109 rows with current libraries
def train_fallback(df):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler, LabelEncoder
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score

    try:
        from xgboost import XGBClassifier

        have_xgb = True
    except Exception:
        have_xgb = False

    fitted, cv_rows = {}, []
    for key, cfg in ENV_SETTINGS.items():
        feats = cfg["features"]
        sub = df[df["Env"] == cfg["env_name"]].dropna(subset=feats + ["Stability"])
        X = sub[feats].values.astype(float)
        le = LabelEncoder()
        y = le.fit_transform(sub["Stability"])
        if key == "SGF":
            clf, algo = KNeighborsClassifier(n_neighbors=1), "kNN (k=1)"
        elif have_xgb:
            clf, algo = XGBClassifier(random_state=0, eval_metric="mlogloss"), "XGBoost"
        else:
            clf, algo = GradientBoostingClassifier(random_state=0), "GradientBoosting (xgboost not installed)"
        pipe = make_pipeline(MinMaxScaler(), clf)
        pred = cross_val_predict(pipe, X, y, cv=KFold(5, shuffle=True, random_state=0))
        cv_rows.append(
            {
                "Fluid": key,
                "Rows": len(sub),
                "Algorithm": algo,
                "CV accuracy": round(accuracy_score(y, pred), 3),
                "CV balanced accuracy": round(balanced_accuracy_score(y, pred), 3),
                "CV weighted F1": round(f1_score(y, pred, average="weighted"), 3),
            }
        )
        pipe.fit(X, y)
        fitted[key] = (pipe, le)

    def predict(env_key, X):
        pipe, le = fitted[env_key]
        return le.inverse_transform(pipe.predict(np.asarray(X, dtype=float)))

    return {
        "name": "Retrained on your CSV with current libraries (approximation of the paper's models)",
        "predict": predict,
        "cv": pd.DataFrame(cv_rows),
    }


# --------------------------------------------------------------------------- orchestration
def run_predictions(entries, mode, engine, mw_range=None):
    needed = sorted(set(SGF_FEATURES) | set(SIF_FEATURES))
    rows, feat_rows, ok_idx = [], [], []

    for name, val in entries:
        row = {
            "Peptide": name,
            "Input": val,
            "SMILES_used": "",
            "Mw (Da)": np.nan,
            "LogP": np.nan,
            "TPSA": np.nan,
            "RotBonds": np.nan,
            "SGF_prediction": "",
            "SIF_prediction": "",
            "Pepsin_sites*": "",
            "Trypsin_sites*": "",
            "Chymotrypsin_sites*": "",
            "Notes": "",
        }
        mol, err = build_mol(val, mode)
        if mol is None:
            row["Notes"] = "Skipped: " + err
            rows.append(row)
            continue

        feats = compute_features(mol, needed)
        row["SMILES_used"] = smiles_of(mol)
        row["Mw (Da)"] = round(feats["ExactMolWt"], 2)
        row["LogP"] = round(feats["MolLogP"], 2)
        row["TPSA"] = round(feats["TPSA"], 1)
        row["RotBonds"] = int(feats["NumRotatableBonds"])
        notes = []
        if mode == "sequence":
            p, t, c = cleavage_sites(val)
            row["Pepsin_sites*"], row["Trypsin_sites*"], row["Chymotrypsin_sites*"] = p, t, c
            notes.append("linear, free ends, all-L assumed")
            if "C" in val:
                notes.append("Cys as free thiol (no disulfide)")
            if len(val) < 3:
                notes.append("very short peptide")
        if mw_range and not (mw_range[0] <= feats["ExactMolWt"] <= mw_range[1]):
            notes.append(f"Mw outside training range {mw_range[0]:.0f}-{mw_range[1]:.0f} Da: low confidence")
        row["Notes"] = "; ".join(notes)
        rows.append(row)
        feat_rows.append(feats)
        ok_idx.append(len(rows) - 1)

    if feat_rows:
        F = pd.DataFrame(feat_rows)
        for key in ("SGF", "SIF"):
            labels = engine["predict"](key, F[ENV_SETTINGS[key]["features"]].values)
            for i, lab in zip(ok_idx, labels):
                rows[i][f"{key}_prediction"] = str(lab)

    return pd.DataFrame(rows)
