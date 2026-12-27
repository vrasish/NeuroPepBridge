"""
Plots and plain-language summary for the GI-stability app.
No Streamlit imports (so it can be tested alone). All text is black on white.
"""
import io

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

CLASSES = ["Stable", "Partly Stable", "Not Stable"]
# light colours so black text stays readable on top of them
COLORS = {"Stable": "#8fd19e", "Partly Stable": "#ffe08a", "Not Stable": "#f4a5a0"}
FLUID_COLORS = {"SGF": "#9ecae1", "SIF": "#fdc086"}

RC = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "axes.titlecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "legend.labelcolor": "black",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
}


def predicted(result):
    """Rows that actually received predictions."""
    ok = (result["SGF_prediction"].astype(str) != "") & (result["SIF_prediction"].astype(str) != "")
    return result[ok].copy()


def fig_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    return buf.getvalue()


# ----------------------------------------------------------------------------- 1. counts
def fig_counts(res):
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        x = np.arange(len(CLASSES))
        w = 0.38
        sgf = [int((res["SGF_prediction"] == c).sum()) for c in CLASSES]
        sif = [int((res["SIF_prediction"] == c).sum()) for c in CLASSES]
        b1 = ax.bar(x - w / 2, sgf, w, label="SGF (stomach)", color=FLUID_COLORS["SGF"], edgecolor="black")
        b2 = ax.bar(x + w / 2, sif, w, label="SIF (intestine)", color=FLUID_COLORS["SIF"], edgecolor="black")
        top = max(sgf + sif + [1])
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + top * 0.015, str(int(b.get_height())),
                        ha="center", va="bottom", color="black")
        ax.set_xticks(x)
        ax.set_xticklabels(CLASSES)
        ax.set_ylabel("Number of peptides")
        ax.set_ylim(0, top * 1.18)
        ax.set_title("How many peptides fall in each class")
        ax.legend()
        fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 2. SGF vs SIF matrix
def fig_combo(res):
    with plt.rc_context(RC):
        tab = pd.crosstab(res["SGF_prediction"], res["SIF_prediction"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        fig, ax = plt.subplots(figsize=(5.6, 4.6))
        vmax = max(int(tab.values.max()), 1) * 1.7
        ax.imshow(tab.values, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(range(3))
        ax.set_xticklabels(CLASSES)
        ax.set_yticks(range(3))
        ax.set_yticklabels(CLASSES)
        ax.set_xlabel("SIF (intestine) prediction")
        ax.set_ylabel("SGF (stomach) prediction")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, int(tab.values[i, j]), ha="center", va="center", color="black", fontsize=14, fontweight="bold")
        for sp in ax.spines.values():
            sp.set_visible(True)
        ax.set_title("Stomach vs intestine: how the two answers combine")
        fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 3. size by class
def fig_mass(res):
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
        rng = np.random.default_rng(0)
        for ax, key, title in zip(axes, ("SGF", "SIF"), ("Stomach (SGF)", "Intestine (SIF)")):
            present = [c for c in CLASSES if (res[f"{key}_prediction"] == c).any()]
            data = [res.loc[res[f"{key}_prediction"] == c, "Mw (Da)"].astype(float).values for c in present]
            if data:
                bp = ax.boxplot(data, positions=range(len(present)), widths=0.5, patch_artist=True, showfliers=False,
                                medianprops={"color": "black", "linewidth": 2}, whiskerprops={"color": "black"},
                                capprops={"color": "black"}, boxprops={"edgecolor": "black"})
                for patch, c in zip(bp["boxes"], present):
                    patch.set_facecolor(COLORS[c])
                for i, d in enumerate(data):
                    ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=16, color="black", alpha=0.6, zorder=3)
                ax.set_xticks(range(len(present)))
                ax.set_xticklabels([f"{c}\n(n={len(d)})" for c, d in zip(present, data)])
            ax.axhline(3000, color="black", linestyle="--", linewidth=1)
            ax.text(0.99, 3000, " 3000 Da", transform=ax.get_yaxis_transform(), ha="right", va="bottom", color="black", fontsize=9)
            ax.set_title(title)
        axes[0].set_ylabel("Molecular weight (Da)")
        fig.suptitle("Size of the peptides in each predicted class", fontweight="bold", color="black")
        fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 4. domain check vs training peptides
def fig_domain(res, train):
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        panels = [("TPSA", "TPSA", "Polar surface area, TPSA (Å²)", 1250), ("MolLogP", "LogP", "Oiliness, LogP", None)]
        for ax, (tcol, rcol, ylabel, hline) in zip(axes, panels):
            for c in CLASSES:
                t = train[train["Stability"] == c]
                ax.scatter(t["Mw"], t[tcol], s=45, color=COLORS[c], edgecolor="black", linewidth=0.4, alpha=0.9, zorder=2)
            ax.scatter(res["Mw (Da)"], res[rcol], s=60, marker="D", color="white", edgecolor="black", linewidth=1.4, zorder=4)
            ax.axvline(3000, color="black", linestyle="--", linewidth=1)
            if hline:
                ax.axhline(hline, color="black", linestyle="--", linewidth=1)
            ax.set_xlabel("Molecular weight (Da)")
            ax.set_ylabel(ylabel)
        handles = [Line2D([0], [0], marker="o", linestyle="", markerfacecolor=COLORS[c], markeredgecolor="black", label=f"Training: {c}") for c in CLASSES]
        handles.append(Line2D([0], [0], marker="D", linestyle="", markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.4, label="Your peptides"))
        axes[1].legend(handles=handles, loc="best", fontsize=9)
        fig.suptitle("Do your peptides look like the peptides the model learned from?", fontweight="bold", color="black")
        fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 5. protease sites
def fig_protease(res):
    cols = ["Pepsin_sites*", "Trypsin_sites*", "Chymotrypsin_sites*"]
    num = res.copy()
    for c in cols:
        num[c] = pd.to_numeric(num[c], errors="coerce")
    if num[cols].isna().all().all():
        return None
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        # left: pepsin vs SGF class
        present = [c for c in CLASSES if (num["SGF_prediction"] == c).any()]
        means = [num.loc[num["SGF_prediction"] == c, "Pepsin_sites*"].mean() for c in present]
        ns = [int((num["SGF_prediction"] == c).sum()) for c in present]
        bars = axes[0].bar(range(len(present)), means, color=[COLORS[c] for c in present], edgecolor="black")
        for b, m in zip(bars, means):
            axes[0].text(b.get_x() + b.get_width() / 2, m + 0.05, f"{m:.1f}", ha="center", va="bottom", color="black")
        axes[0].set_xticks(range(len(present)))
        axes[0].set_xticklabels([f"{c}\n(n={n})" for c, n in zip(present, ns)])
        axes[0].set_ylabel("Average pepsin sites per peptide")
        axes[0].set_title("Stomach (SGF)")
        # right: trypsin + chymotrypsin vs SIF class
        present = [c for c in CLASSES if (num["SIF_prediction"] == c).any()]
        x = np.arange(len(present))
        w = 0.38
        tr = [num.loc[num["SIF_prediction"] == c, "Trypsin_sites*"].mean() for c in present]
        ch = [num.loc[num["SIF_prediction"] == c, "Chymotrypsin_sites*"].mean() for c in present]
        ns = [int((num["SIF_prediction"] == c).sum()) for c in present]
        b1 = axes[1].bar(x - w / 2, tr, w, label="Trypsin", color="#c7b8ea", edgecolor="black")
        b2 = axes[1].bar(x + w / 2, ch, w, label="Chymotrypsin", color="#b5e0d6", edgecolor="black")
        for bars in (b1, b2):
            for b in bars:
                axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.1f}", ha="center", va="bottom", color="black")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f"{c}\n(n={n})" for c, n in zip(present, ns)])
        axes[1].set_ylabel("Average sites per peptide")
        axes[1].set_title("Intestine (SIF)")
        axes[1].legend()
        fig.suptitle("Simple protease-site counts (a hint only, not part of the paper's model)", fontweight="bold", color="black")
        fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 6. per-peptide map
def fig_peptide_map(res, max_rows=80):
    shown = res.head(max_rows)
    n = len(shown)
    code = {c: i for i, c in enumerate(CLASSES)}
    grid = np.array([[code[a], code[b]] for a, b in zip(shown["SGF_prediction"], shown["SIF_prediction"])])
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(5.5, max(2.6, 0.27 * n + 1.4)))
        ax.imshow(grid, cmap=ListedColormap([COLORS[c] for c in CLASSES]), aspect="auto", vmin=0, vmax=2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["SGF\n(stomach)", "SIF\n(intestine)"])
        ax.xaxis.tick_top()
        ax.set_yticks(range(n))
        ax.set_yticklabels([str(p)[:28] for p in shown["Peptide"]], fontsize=8)
        for i in range(n):
            for j in range(2):
                ax.text(j, i, CLASSES[grid[i, j]], ha="center", va="center", color="black", fontsize=8)
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="black", linewidth=0.6)
        ax.tick_params(which="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        title = "Prediction for every peptide" + (f" (first {max_rows} of {len(res)})" if len(res) > max_rows else "")
        ax.set_title(title, pad=34)
        fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- plain-language summary
def _pct(n, total):
    return 0.0 if total == 0 else 100.0 * n / total


def build_summary(result, train, mw_range):
    """Return (metrics dict, list of markdown bullet strings)."""
    res = predicted(result)
    n_in, n = len(result), len(res)
    out = []
    metrics = {"n_in": n_in, "n": n}
    if n == 0:
        return metrics, ["No peptide could be predicted. See the Notes column for the reasons."]

    skipped = n_in - n
    out.append(f"**{n} of {n_in} peptides were predicted**" + (f"; {skipped} were skipped (see the Notes column)." if skipped else "."))

    stable_pct = {}
    for key, name in (("SGF", "stomach fluid (SGF)"), ("SIF", "intestinal fluid (SIF)")):
        c = {k: int((res[f"{key}_prediction"] == k).sum()) for k in CLASSES}
        stable_pct[key] = _pct(c["Stable"], n)
        metrics[f"{key}_stable"] = c["Stable"]
        out.append(
            f"In **{name}**: {c['Stable']} Stable ({_pct(c['Stable'], n):.0f}%), "
            f"{c['Partly Stable']} Partly Stable ({_pct(c['Partly Stable'], n):.0f}%), "
            f"{c['Not Stable']} Not Stable ({_pct(c['Not Stable'], n):.0f}%)."
        )
    diff = stable_pct["SGF"] - stable_pct["SIF"]
    g_tr, i_tr = train[train["Env"] == "Gastric"], train[train["Env"] == "Intestinal"]
    g_pct = _pct(int((g_tr["Stability"] == "Stable").sum()), len(g_tr))
    i_pct = _pct(int((i_tr["Stability"] == "Stable").sum()), len(i_tr))
    if diff >= 10:
        out.append(f"More peptides are predicted to survive the stomach than the intestine. This matches the training data, where {g_pct:.0f}% of gastric rows but only {i_pct:.0f}% of intestinal rows were Stable.")
    elif diff <= -10:
        out.append(f"More peptides are predicted to survive the intestine than the stomach. This is the opposite of the training data ({g_pct:.0f}% Stable in gastric rows vs {i_pct:.0f}% in intestinal rows), so check the 'Size & domain' tab to see whether your peptides resemble the training set.")
    else:
        out.append("The share of Stable peptides is similar in the two fluids.")

    both = res[(res["SGF_prediction"] == "Stable") & (res["SIF_prediction"] == "Stable")]
    neither = res[(res["SGF_prediction"] == "Not Stable") & (res["SIF_prediction"] == "Not Stable")]
    gastric_only = res[(res["SGF_prediction"] == "Stable") & (res["SIF_prediction"] == "Not Stable")]
    metrics["both_stable"] = len(both)
    names = lambda d: ", ".join(str(x)[:30] for x in d["Peptide"].head(8)) + (" ..." if len(d) > 8 else "")
    out.append(f"**Stable in both fluids: {len(both)}**" + (f" ({names(both)}). These are the best candidates to test in the lab first." if len(both) else ". None, so no peptide is predicted to get through both fluids."))
    out.append(f"**Not Stable in both: {len(neither)}**" + (f" ({names(neither)})." if len(neither) else "."))
    if len(gastric_only):
        out.append(f"{len(gastric_only)} peptide(s) are predicted to survive the stomach but not the intestine. For these, protection from intestinal enzymes would be the main problem to solve.")

    # size
    for key in ("SGF", "SIF"):
        s = res.loc[res[f"{key}_prediction"] == "Stable", "Mw (Da)"].astype(float)
        u = res.loc[res[f"{key}_prediction"] == "Not Stable", "Mw (Da)"].astype(float)
        if len(s) >= 1 and len(u) >= 1:
            out.append(f"Size ({key}): Stable peptides have a median mass of {s.median():.0f} Da versus {u.median():.0f} Da for Not Stable ones.")
    big = int((res["Mw (Da)"].astype(float) > 3000).sum())
    st_all = train[train["Stability"] == "Stable"]
    small_stable = int((st_all["Mw"] <= 3000).sum())
    big_rows = train[train["Mw"] > 3000]
    out.append(
        f"{big} of {n} peptides are above 3000 Da. In the training data, {small_stable} of the {len(st_all)} Stable rows are at or below 3000 Da, "
        f"and only {int((big_rows['Stability'] == 'Stable').sum())} of {len(big_rows)} rows above 3000 Da were Stable."
    )

    # domain
    lo, hi = mw_range
    outside = int(((res["Mw (Da)"].astype(float) < lo) | (res["Mw (Da)"].astype(float) > hi)).sum())
    metrics["outside"] = outside
    if outside:
        out.append(f"**{outside} peptide(s) are outside the mass range of the training data ({lo:.0f}-{hi:.0f} Da)**, so those predictions are especially uncertain.")
    tp = pd.to_numeric(res["TPSA"], errors="coerce")
    hi_tpsa = int((tp > 1250).sum())
    if hi_tpsa:
        tp_rows = train[train["TPSA"] > 1250]
        out.append(f"{hi_tpsa} peptide(s) have a polar surface area above 1250 Å². In the training data only {int((tp_rows['Stability'] == 'Stable').sum())} of {len(tp_rows)} such rows were Stable.")

    # protease sites
    cols = ["Pepsin_sites*", "Trypsin_sites*", "Chymotrypsin_sites*"]
    num = res.copy()
    for c in cols:
        num[c] = pd.to_numeric(num[c], errors="coerce")
    if not num[cols].isna().all().all():
        tc = num["Trypsin_sites*"] + num["Chymotrypsin_sites*"]
        s, u = tc[num["SIF_prediction"] == "Stable"], tc[num["SIF_prediction"] == "Not Stable"]
        if len(s) and len(u):
            out.append(f"Protease sites: SIF-Stable peptides have on average {s.mean():.1f} trypsin + chymotrypsin sites, versus {u.mean():.1f} for SIF-Not Stable ones. Fewer sites usually means fewer places to be cut, but this is only a rough hint.")

    out.append(
        "**How much to trust this:** the model learned from only 109 lab experiments, mostly peptide drugs, and reached about 75% (SGF) and 69% (SIF) accuracy in the paper's tests. "
        "Use these results to decide which peptides to test first, not as final proof."
    )
    return metrics, out


# ----------------------------------------------------------------------------- BBB model plots
def fig_cm_roc(y, probs, title):
    from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
        pred = (np.asarray(probs) >= 0.5).astype(int)
        cm = confusion_matrix(y, pred, labels=[0, 1])
        axes[0].imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1) * 1.7)
        axes[0].set_xticks([0, 1])
        axes[0].set_xticklabels(["BBB Negative", "BBB Positive"])
        axes[0].set_yticks([0, 1])
        axes[0].set_yticklabels(["BBB Negative", "BBB Positive"])
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                axes[0].text(j, i, int(cm[i, j]), ha="center", va="center", color="black", fontsize=14, fontweight="bold")
        for sp in axes[0].spines.values():
            sp.set_visible(True)
        axes[0].set_title("Confusion matrix (test set)")
        if len(set(y)) == 2:
            fpr, tpr, _ = roc_curve(y, probs)
            axes[1].plot(fpr, tpr, color="#1f5f8b", linewidth=2, label=f"Ensemble (AUROC = {roc_auc_score(y, probs):.3f})")
        axes[1].plot([0, 1], [0, 1], "k--", label="Random guess")
        axes[1].set_xlabel("False positive rate")
        axes[1].set_ylabel("True positive rate")
        axes[1].set_title("ROC curve")
        axes[1].legend(loc="lower right")
        axes[1].grid(alpha=0.3)
        fig.suptitle(title, fontweight="bold", color="black")
        fig.tight_layout()
    return fig
