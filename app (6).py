"""
PepBridge-AI  -  integrated peptide analysis (Streamlit)
Run:  streamlit run app.py
Files next to app.py: gi_core.py, gi_plots.py, bbb_core.py, peptide_stability.csv, .streamlit/config.toml
Optional: the authors' model/ folder (Wang et al. 2023) and BBB_Positive_Peptides.csv / BBB_Negative_Peptides.csv
"""
import os

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import bbb_core as bb
import gi_core as core
import gi_plots as gp

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "peptide_stability.csv")
MODEL_DIR = os.path.join(HERE, "model")
POS_PATH = os.path.join(HERE, "BBB_Positive_Peptides.csv")
NEG_PATH = os.path.join(HERE, "BBB_Negative_Peptides.csv")

st.set_page_config(page_title="PepBridge-AI", page_icon="🧪", layout="wide")

# ---- black text on white background everywhere (belt and braces with .streamlit/config.toml)
st.markdown(
    """
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], [data-testid="stHeader"] {background-color:#FFFFFF !important;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp p, .stApp li, .stApp label, .stApp span,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stMetricLabel"], .stApp [data-testid="stMetricValue"], .stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stExpander"] summary, .stApp [data-testid="stAlert"] * , .stApp button[role="tab"] {color:#000000 !important;}
.stApp [data-testid="stSidebar"] * {color:#000000 !important;}
.stApp button[kind="primary"], .stApp button[kind="primary"] * {color:#FFFFFF !important;}
</style>
""",
    unsafe_allow_html=True,
)

CLASS_COLORS = {"Stable": "#8fd19e", "Partly Stable": "#ffe08a", "Not Stable": "#f4a5a0", "Positive": "#8fd19e", "Negative": "#f4a5a0"}


def colour(v):
    return f"background-color: {CLASS_COLORS[v]}; color: #000000" if v in CLASS_COLORS else "color: #000000"


def show_df(df, colour_cols=()):
    style = df.style
    apply_cell = getattr(style, "map", None) or style.applymap
    cols = [c for c in colour_cols if c in df.columns]
    st.dataframe(apply_cell(colour, subset=cols) if cols else style, use_container_width=True, hide_index=True)


def show_fig(fig, name):
    st.pyplot(fig)
    st.download_button("Download PNG", gp.fig_png(fig), file_name=f"{name}.png", mime="image/png", key=f"dl_{name}")
    plt.close(fig)


# ------------------------------------------------------------------ sidebar + GI engine
@st.cache_resource(show_spinner="Preparing the GI models...")
def get_engine(use_paper_models, csv_key, _df):
    notes = []
    if use_paper_models:
        engine, msg = core.load_paper_models(MODEL_DIR)
        if engine is not None:
            return engine, notes
        notes.append(msg + " Using retrained models instead.")
    return core.train_fallback(_df), notes


with st.sidebar:
    st.header("GI-model settings")
    prefer_paper = st.checkbox(
        "Try the authors' pretrained models first", value=True,
        help="Needs the model/ folder from their GitHub repo and the old library versions (scikit-learn 0.24.2, xgboost 1.3.3). "
        "If loading fails the app retrains the same model types on peptide_stability.csv.",
    )
    train_df, csv_key = None, "disk"
    if os.path.exists(CSV_PATH):
        train_df = core.load_dataset(CSV_PATH)
    else:
        up_csv = st.file_uploader("peptide_stability.csv (training table)", type="csv")
        if up_csv is not None:
            train_df = core.load_dataset(up_csv)
            csv_key = f"{up_csv.name}-{up_csv.size}"
    engine, mw_range = None, (300.0, 5800.0)
    if train_df is not None:
        engine, engine_notes = get_engine(prefer_paper, csv_key, train_df)
        mw_range = (float(train_df["Mw"].min()), float(train_df["Mw"].max()))
        st.success("Engine: " + engine["name"])
        for n in engine_notes:
            st.warning(n)
    else:
        st.info("Add peptide_stability.csv next to app.py (or upload it here) to enable the GI predictions.")

st.title("🧪 PepBridge-AI")
st.caption("Peptide analysis in five steps: input, gastrointestinal stability (paper-based model), physicochemical properties, a blood-brain-barrier (BBB) model, and one final table.")

tabs = st.tabs(["1. Input", "2. GI stability (SGF / SIF)", "3. PhysChem & heuristics", "4. BBB ML model", "5. Final output"])


# ------------------------------------------------------------------ helpers for input
def parse_input(text):
    lines = text.splitlines()
    first = next((l for l in lines if l.strip()), "")
    if "," in first and "seq" in first.lower():  # CSV with a header such as 'Sequence,...'
        entries = [(f"Peptide_{i + 1}", s) for i, s in enumerate(bb.read_sequences(text.encode()))]
    else:
        if first.strip().lower() in ("sequence", "sequences", "peptide", "peptides"):
            lines = lines[lines.index(first) + 1:]
        entries = core.parse_peptide_text("\n".join(lines), "sequence")
    valid, invalid, seen = [], [], set()
    for name, seq in entries:
        seq = bb.clean_sequence(seq)
        if not bb.is_valid(seq):
            invalid.append((name, seq))
        elif seq not in seen:
            seen.add(seq)
            valid.append((name, seq))
    return valid, invalid


# ------------------------------------------------------------------ TAB 1
with tabs[0]:
    st.subheader("Step 1: upload or paste your peptide list")
    c1, c2 = st.columns(2)
    with c1:
        up = st.file_uploader("Upload a .txt / .csv / .fasta file (one sequence per line)", type=["txt", "csv", "fasta", "fa"])
    with c2:
        pasted = st.text_area("...or paste here", height=150, placeholder="One per line, e.g.\nAngII,DRVYIHPF\nRPPGFSPFR\nYGGFL")
    st.caption("Accepted: `SEQUENCE`, `name,SEQUENCE`, `name SEQUENCE`, FASTA, or a CSV with a column called Sequence. Standard 20 amino-acid letters only. Duplicate sequences are merged.")
    text = up.getvalue().decode("utf-8", errors="ignore") if up is not None else pasted

    if st.button("Load & validate peptides", type="primary", disabled=not text.strip()):
        valid, invalid = parse_input(text)
        for k in ("gi", "gi_error", "bbb_pred"):
            st.session_state.pop(k, None)
        st.session_state["entries"], st.session_state["invalid"] = valid, invalid
        if valid:
            st.session_state["phys"] = bb.add_heuristics(bb.physchem_table(valid))
            if engine is None:
                st.session_state["gi_error"] = "peptide_stability.csv not found, so the GI model is not available."
            else:
                try:
                    with st.spinner("Running the GI stability model..."):
                        st.session_state["gi"] = core.run_predictions(valid, "sequence", engine, mw_range=mw_range)
                except ImportError:
                    st.session_state["gi_error"] = "RDKit is not installed (pip install rdkit). The other tabs still work."
                except Exception as e:  # show the real reason
                    st.session_state["gi_error"] = f"{type(e).__name__}: {e}"

    if "entries" in st.session_state:
        v, inv = st.session_state["entries"], st.session_state["invalid"]
        st.success(f"Loaded {len(v)} unique valid peptide(s).")
        if inv:
            st.warning(f"Skipped {len(inv)} invalid line(s) (non-standard letters or empty): " + ", ".join(f"{n}" for n, _ in inv[:8]) + (" ..." if len(inv) > 8 else ""))
        st.dataframe(pd.DataFrame(v, columns=["Peptide", "Sequence"]).head(15), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ TAB 2
with tabs[1]:
    st.subheader("Step 2: gastrointestinal stability (SGF = stomach, SIF = intestine)")
    st.caption("Method of Wang et al. 2023 (Int. J. Pharm. 634:122643): structure-based descriptors -> kNN (SGF) / XGBoost (SIF). A screening estimate, not a lab result.")
    if "entries" not in st.session_state:
        st.info("Load peptides in tab 1 first.")
    elif "gi_error" in st.session_state:
        st.error(st.session_state["gi_error"])
    elif "gi" in st.session_state:
        result = st.session_state["gi"]
        res = gp.predicted(result)
        metrics, bullets = gp.build_summary(result, train_df, mw_range)
        if res.empty:
            st.warning("No peptide could be predicted. See the Notes column.")
            show_df(result)
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Peptides predicted", f"{metrics['n']} / {metrics['n_in']}")
            m2.metric("Stable in SGF", f"{metrics['SGF_stable']} ({100 * metrics['SGF_stable'] / metrics['n']:.0f}%)")
            m3.metric("Stable in SIF", f"{metrics['SIF_stable']} ({100 * metrics['SIF_stable'] / metrics['n']:.0f}%)")
            m4.metric("Stable in both", metrics["both_stable"])
            t_tab, t_over, t_dom, t_prot, t_map, t_int, t_rel = st.tabs(
                ["Table", "Overview", "Size & domain", "Protease sites", "Per-peptide map", "Interpretation", "Reliability"]
            )
            with t_tab:
                show_df(result, ["SGF_prediction", "SIF_prediction"])
                st.download_button("Download GI results (CSV)", result.to_csv(index=False).encode(), "gi_stability_predictions.csv", "text/csv")
                st.caption("*Protease-site columns are a simplified rule-based count (pepsin: after F/L/W/Y; trypsin: after K/R; chymotrypsin: after F/Y/W; none before P). They are not part of the paper's model.")
            with t_over:
                a, b = st.columns(2)
                with a:
                    show_fig(gp.fig_counts(res), "gi_class_counts")
                with b:
                    show_fig(gp.fig_combo(res), "gi_sgf_vs_sif")
            with t_dom:
                show_fig(gp.fig_mass(res), "gi_mass_by_class")
                show_fig(gp.fig_domain(res, train_df), "gi_domain_check")
                st.caption("Diamonds are your peptides; coloured dots are the lab-tested peptides the model learned from. Dashed lines mark 3000 Da and 1250 Å², beyond which almost all training peptides were not Stable. Diamonds far from the dots are extrapolations.")
            with t_prot:
                f = gp.fig_protease(res)
                if f is None:
                    st.info("Protease-site counts are only available for sequence input.")
                else:
                    show_fig(f, "gi_protease_sites")
            with t_map:
                show_fig(gp.fig_peptide_map(res), "gi_peptide_map")
            with t_int:
                st.markdown("#### What the results say")
                for b_ in bullets:
                    st.markdown("- " + b_)
            with t_rel:
                st.markdown(
                    f"""
- **Small, drug-like training data:** 109 lab incubations from 16 papers, mostly peptide drugs of {mw_range[0]:.0f}-{mw_range[1]:.0f} Da. The paper reports about 75% (SGF) and 69% (SIF) accuracy.
- **Plain peptides assumed:** sequences become linear L-peptides with free ends; disulfides, amidation, D-amino acids and cyclisation are not represented.
- **Labels:** Stable = more than 50% left at 120 min; Not Stable = less than 50% at 30 min; Partly Stable = in between.
- **Training peptides** (e.g. oxytocin, glucagon) are predicted from data the model has already seen.
- If the authors' pickled models cannot load, the app retrains the same model types on your CSV (close to, but not identical to, the published models).
"""
                )
                if engine is not None and engine.get("cv") is not None:
                    st.markdown("**5-fold cross-validation of the retrained models (computed now):**")
                    st.dataframe(engine["cv"], hide_index=True)

# ------------------------------------------------------------------ TAB 3
with tabs[2]:
    st.subheader("Step 3: physicochemical properties and illustrative heuristics")
    if "phys" not in st.session_state:
        st.info("Load peptides in tab 1 first.")
    else:
        phys = st.session_state["phys"]
        st.markdown("**Calculated properties** (length, isoelectric point, hydropathy, protease-site counts):")
        show_df(phys[["Peptide", "Sequence", "Length", "pI", "GRAVY_H", "Pepsin_sites", "Trypsin_sites", "Chymotrypsin_sites", "Sites_per_10aa"]])
        st.markdown("**Illustrative heuristics** (hand-made formulas from the original notebook):")
        st.warning("These three columns use invented coefficients. They are **not fitted to data and not validated**, so treat them as rough ranking hints only, never as Caco-2, BBB or serum measurements.")
        show_df(phys[["Peptide", "Caco2_proxy", "BBB_heuristic_score", "Serum_proxy_score", "Serum_proxy_class"]])
        st.download_button("Download properties (CSV)", phys.to_csv(index=False).encode(), "physchem_heuristics.csv", "text/csv")

# ------------------------------------------------------------------ TAB 4
with tabs[3]:
    st.subheader("Step 4: BBB machine-learning model (random-forest ensemble on Length + pI)")
    st.caption("Positive = peptides that cross the BBB, Negative = peptides that do not. Length and pI are always recomputed from the sequences.")
    ca, cb = st.columns(2)
    with ca:
        up_pos = st.file_uploader("Positive peptides (CSV or TXT)", type=["csv", "txt"], key="pos")
    with cb:
        up_neg = st.file_uploader("Negative peptides (CSV or TXT)", type=["csv", "txt"], key="neg")

    def get_seqs(upload, path):
        if upload is not None:
            return bb.read_sequences(upload.getvalue())
        if os.path.exists(path):
            with open(path, "rb") as f:
                return bb.read_sequences(f.read())
        return None

    use_split = "Similarity-aware split (recommended)"
    pos_seqs, neg_seqs = get_seqs(up_pos, POS_PATH), get_seqs(up_neg, NEG_PATH)
    if pos_seqs is None or neg_seqs is None:
        st.info("Upload both files (or place BBB_Positive_Peptides.csv and BBB_Negative_Peptides.csv next to app.py).")
    else:
        st.write(f"Found {len(pos_seqs)} positive and {len(neg_seqs)} negative sequences (before cleaning).")
        s1, s2, s3 = st.columns(3)
        n_batches = s1.slider("Number of batches", 1, 30, 20, help="Each model sees all positives and 1/N of the negatives.")
        trees = s2.slider("Trees per model", 50, 300, 160, step=10)
        test_size = s3.slider("Test fraction", 0.1, 0.4, 0.2, step=0.05)
        use_split = st.radio("Model to use for predicting your peptides", ["Similarity-aware split (recommended)", "Random split (original)"], horizontal=True)
        if st.button("Train & evaluate", type="primary"):
            try:
                with st.spinner("Training (grouping similar sequences, two splits, baselines)..."):
                    st.session_state["bbb_res"] = bb.run_bbb_experiment(pos_seqs, neg_seqs, n_batches, trees, test_size)
            except Exception as e:
                st.session_state.pop("bbb_res", None)
                st.error(f"Training failed: {type(e).__name__}: {e}")

    if "bbb_res" in st.session_state:
        R = st.session_state["bbb_res"]
        key = "cluster" if use_split.startswith("Similarity") else "random"
        S = R["splits"][key]
        st.markdown("#### Results")
        rows = []
        for k, label in (("cluster", "Similarity-aware split"), ("random", "Random split")):
            d = {"Split": label, "Models": R["splits"][k]["n_batches"], "Train": R["splits"][k]["n_train"], "Test": R["splits"][k]["n_test"]}
            d.update({m: round(v, 3) for m, v in R["splits"][k]["metrics"].items()})
            rows.append(d)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.markdown("**Single-feature baselines** (AUROC on the same test set; if these are close to the ensemble, the model is not learning much beyond them):")
        bl = pd.DataFrame({"Similarity-aware": R["splits"]["cluster"]["baseline"], "Random": R["splits"]["random"]["baseline"]}).round(3).reset_index().rename(columns={"index": "Features"})
        st.dataframe(bl, hide_index=True, use_container_width=True)
        show_fig(gp.fig_cm_roc(S["y_test"], S["probs"], "Ensemble performance on held-out peptides (" + ("similarity-aware split" if key == "cluster" else "random split") + ")"), "bbb_cm_roc")
        st.markdown("#### Interpretation")
        for b_ in bb.interpret_bbb(R):
            st.markdown("- " + b_)

        if "phys" in st.session_state:
            phys = st.session_state["phys"]
            probs = bb.predict_bbb(S["models"], phys)
            st.session_state["bbb_pred"] = pd.DataFrame({
                "Sequence": phys["Sequence"], "BBB_ML_probability": probs.round(4),
                "BBB_ML_class": ["Positive" if p >= 0.5 else "Negative" for p in probs],
            })
            st.markdown("#### Predictions for your peptides")
            show_df(pd.concat([phys[["Peptide"]], st.session_state["bbb_pred"]], axis=1), ["BBB_ML_class"])
            st.caption("The model only sees Length and pI, so this is a baseline. A probability near 0.5 means the model has no strong opinion.")
        else:
            st.info("Load peptides in tab 1 to get predictions for them.")

# ------------------------------------------------------------------ TAB 5
with tabs[4]:
    st.subheader("Step 5: final integrated output")
    if "phys" not in st.session_state:
        st.info("Load peptides in tab 1 first.")
    else:
        phys = st.session_state["phys"]
        final = phys[["Peptide", "Sequence", "Length", "pI", "GRAVY_H", "Pepsin_sites", "Trypsin_sites", "Chymotrypsin_sites"]].copy()
        if "gi" in st.session_state:
            g = st.session_state["gi"][["Input", "SGF_prediction", "SIF_prediction", "Mw (Da)", "LogP", "TPSA", "Notes"]].rename(columns={"Input": "Sequence", "Notes": "GI_notes"})
            final = final.merge(g, on="Sequence", how="left")
        else:
            for c in ("SGF_prediction", "SIF_prediction", "Mw (Da)", "LogP", "TPSA", "GI_notes"):
                final[c] = "n/a"
        final = final.merge(phys[["Sequence", "Caco2_proxy", "BBB_heuristic_score", "Serum_proxy_score", "Serum_proxy_class"]], on="Sequence", how="left")
        if "bbb_pred" in st.session_state:
            final = final.merge(st.session_state["bbb_pred"], on="Sequence", how="left")
        else:
            final["BBB_ML_probability"], final["BBB_ML_class"] = "not run", "not run"
        order = ["Peptide", "Sequence", "SGF_prediction", "SIF_prediction", "BBB_ML_class", "BBB_ML_probability", "Length", "pI", "GRAVY_H",
                 "Mw (Da)", "LogP", "TPSA", "Pepsin_sites", "Trypsin_sites", "Chymotrypsin_sites",
                 "Caco2_proxy", "BBB_heuristic_score", "Serum_proxy_score", "Serum_proxy_class", "GI_notes"]
        final = final[order]
        show_df(final, ["SGF_prediction", "SIF_prediction", "BBB_ML_class"])
        st.download_button("Download final table (CSV)", final.to_csv(index=False).encode(), "PepBridge_AI_final_predictions.csv", "text/csv", type="primary")
        st.markdown(
            "**Which columns to trust how much:** `SGF_prediction` / `SIF_prediction` come from the published model (screening estimate). "
            "`BBB_ML_*` comes from a two-feature baseline (see tab 4 for its checks). "
            "`Caco2_proxy`, `BBB_heuristic_score` and `Serum_proxy_*` are unvalidated heuristics."
        )
