"""Render four 300-DPI publication figures directly from tracked CSV tables with zero hardcoded result numbers."""
import argparse
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, rdCoordGen, rdDepictor

rdDepictor.SetPreferCoordGen(True)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"

TEAL = "#087c73"
NAVY = "#2c5282"
RUST = "#ae582e"
GOLD = "#b7791f"
PLUM = "#7c3aed"
FOREST = "#2f7d4d"
INDIGO = "#3730a3"
CRIMSON = "#b91c1c"
STEEL = "#4a6572"
PALE_STEEL = "#c4d1db"
INK = "#233642"
GRAY = "#52606c"

_SUP_MAP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#acb6bd",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.axisbelow": True,
    "legend.frameon": False,
})


def read(name, **kw):
    return pd.read_csv(ROOT / name, **kw)


def fmt_sci(val: float, digits: int = 2) -> str:
    """Format a small float as '1.27 × 10⁻¹⁶' with Unicode superscript exponent."""
    s = f"{val:.{digits}e}"
    mant, exp_s = s.split("e")
    exp_i = int(exp_s)
    return f"{mant} × 10{str(exp_i).translate(_SUP_MAP)}"


def fmt_signed(val: float, digits: int = 3) -> str:
    sign = "+" if val >= 0 else "−"
    return f"{sign}{abs(val):.{digits}f}"


def save_fig(fig, title, note, filename):
    fig.suptitle(title, x=0.02, y=0.982, ha="left", fontsize=13.4, fontweight="bold", color="#16343a")
    fig.text(0.5, 0.012, note, ha="center", va="bottom", color=GRAY, fontsize=8.5, linespacing=1.34)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / filename, dpi=300, facecolor="white")
    plt.close(fig)


def figure1_associations():
    g = read("serpina1_genetic_variants.csv", low_memory=False)
    assoc = g[g.record == "association"].copy()
    cv = g[(g.record == "clinvar_variant") & (g.gene == "SERPINA1")].copy()

    ot_rel = str(assoc["ot_release"].dropna().iloc[0])
    n_panel_genes = int(assoc["gene"].nunique())

    # Panel A: Open Targets direct scores across AATD, Emphysema, and Liver Cirrhosis
    piv = assoc.pivot_table(index="gene", columns="disease_id", values="score", aggfunc="max").fillna(0.0)
    piv["max_s"] = piv.max(axis=1)
    n_top = 14
    piv = piv.sort_values(["MONDO_0013282", "max_s"], ascending=[True, True]).tail(n_top)

    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 6.9), gridspec_kw={"width_ratios": [1.10, 1.04]})
    fig.subplots_adjust(left=0.10, right=0.97, top=0.85, bottom=0.28, wspace=0.27)

    y = np.arange(len(piv), dtype=float)
    h = 0.25
    a.barh(y + h, piv["MONDO_0013282"], height=h, color=TEAL, label="AATD (MONDO_0013282)")
    a.barh(y, piv["MONDO_0004849"], height=h, color=NAVY, label="Pulmonary emphysema (MONDO_0004849)")
    a.barh(y - h, piv["MONDO_0005155"], height=h, color=RUST, label="Cirrhosis of liver (MONDO_0005155)")
    a.set_yticks(y, piv.index, fontsize=9.0)
    a.set_xlim(0.0, 0.92)
    a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    a.set_xlabel(f"Open Targets {ot_rel} direct score (enableIndirect: false)", fontsize=9.8)
    a.set_title("A.  Direct target–disease association scores", pad=9)
    a.grid(axis="x", alpha=0.16)
    for i, gene in enumerate(piv.index):
        val = float(piv.loc[gene, "MONDO_0013282"])
        emph = float(piv.loc[gene, "MONDO_0004849"])
        if val >= 0.03:
            # Lift label slightly when the adjacent emphysema bar extends past the AATD bar
            y_off = i + h + (0.07 if emph > val + 0.02 else 0.0)
            a.text(val + 0.015, y_off, f"{val:.3f}", va="center", fontsize=8.2, color=TEAL, fontweight="bold")
    a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, fontsize=8.6)

    # Panel B: UniProt-verified SERPINA1 ClinVar P/LP alleles (signal peptide <= 0 in dedicated bin, mature 1-394 in 20-aa bins)
    cv["uniprot_position"] = pd.to_numeric(cv["uniprot_position"], errors="coerce")
    cv["mature_pos"] = cv["uniprot_position"] - 24
    n_sig_pep = int((cv["mature_pos"] <= 0).sum())
    is_trunc = cv["uniprot_change"].astype(str).str.contains(r"Ter|fs|\*", regex=True)
    # Dedicated signal-peptide bin [-23.5, 0.5) followed by exact 20-aa mature bins [0.5, 20.5) ... [380.5, 400.5]
    bins = np.array([-23.5] + [0.5 + 20.0 * k for k in range(21)])
    m_pos = cv.loc[~is_trunc, "mature_pos"].dropna().to_numpy()
    t_pos = cv.loc[is_trunc, "mature_pos"].dropna().to_numpy()

    b.axvspan(-24, 0.5, color="#edf1f4", alpha=0.85, zorder=0, label=f"Signal peptide ≤ 0 (n = {n_sig_pep})")
    b.axvspan(193, 388, color="#e7f3f1", alpha=0.65, zorder=0, label="Cryptic-pocket span (193–388)")
    b.axvspan(342, 358, color="#f7e3db", alpha=0.82, zorder=1, label="RCL hinge & P1 (342–358)")
    b.hist([m_pos, t_pos], bins=bins, stacked=True, color=[NAVY, GOLD], edgecolor="white", linewidth=0.55,
           label=["Missense / in-frame", "Truncating / frameshift"], zorder=3)
    b.axvline(0.5, color="#8b9aa3", ls="-", lw=0.8, zorder=2)
    b.axvline(52, color=STEEL, ls=":", lw=1.0, zorder=4)
    b.axvline(264, color=RUST, ls="--", lw=1.05, zorder=4)
    b.axvline(342, color=CRIMSON, ls="--", lw=1.25, zorder=4)

    ymax = max(12.2, float(np.histogram(cv["mature_pos"].dropna(), bins=bins)[0].max()) + 4.4)
    b.set_ylim(0, ymax)
    b.text(57, ymax * 0.95, "Phe52del\n(Mmalton)", fontsize=8.0, color=STEEL, va="top")
    b.text(257, ymax * 0.95, "S: Glu264Val\n(p.Glu288Val)", fontsize=8.0, color=RUST, ha="right", va="top")
    # Place Z-allele label cleanly to the right of the x=342 line in open upper-right whitespace
    b.text(347, ymax * 0.95, "Z: Glu342Lys\n(p.Glu366Lys)", fontsize=8.0, color=CRIMSON, ha="left", va="top",
           fontweight="bold", bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.90})
    b.set_xlim(-30, 448)
    b.set_xticks([0, 50, 100, 150, 200, 250, 300, 350, 400])
    b.set_xlabel("Mature AAT residue position (≤ 0 signal peptide; 1–394 mature)", fontsize=9.6)
    b.set_ylabel("Strict ClinVar P/LP alleles per bin", fontsize=9.6)
    b.set_title(f"B.  UniProt-verified SERPINA1 alleles (n = {len(cv)})", pad=9)
    b.grid(axis="y", alpha=0.16)
    b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=2, fontsize=8.2)

    save_fig(
        fig,
        "Direct genetic associations and UniProt-verified SERPINA1 ClinVar alleles",
        f"Panel A shows direct target-level Open Targets {ot_rel} scores (zero pagination loss) across the top {n_top} of {n_panel_genes} pre-nominated genes.\n"
        f"Panel B maps all {len(cv)} strict Pathogenic/Likely pathogenic germline SERPINA1 alleles verified against UniProt P01009 ({n_sig_pep} in the 24-aa signal peptide ≤ 0; mature 1–394 in 20-aa bins).",
        "figure1_associations.png",
    )


def figure2_omics():
    hl = read("geo_serpina1_headline.csv")
    ms = read("geo_serpina1_methylation_summary.csv", low_memory=False)
    ct = read("geo_serpina1_contrasts.csv").set_index("contrast_id")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.0))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.91, bottom=0.165, wspace=0.40, hspace=0.45)
    a, b, c, d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: GSE344995 PiZZ iPSC-HLCs SAHA or CBZ vs DMSO
    genes_a = ["TGFB1", "CXCL8", "SERPINB1", "HSPA5", "HSP90B1", "SQSTM1", "LMAN1", "TIMP1", "XBP1", "SERPINA1"]
    s_saha = hl[hl.contrast_id == 2].set_index("gene")
    s_cbz = hl[hl.contrast_id == 3].set_index("gene")
    n_sig_saha = int(ct.loc[2, "n_sig_full_q05"])
    n_sig_cbz = int(ct.loc[3, "n_sig_full_q05"])
    ya = np.arange(len(genes_a), dtype=float)
    for i, gene in enumerate(genes_a):
        r1 = s_saha.loc[gene]
        r2 = s_cbz.loc[gene]
        a.errorbar(r1.difference, i - 0.17, xerr=[[r1.difference - r1.ci_low], [r1.ci_high - r1.difference]],
                   fmt="o", color=TEAL, ecolor=TEAL, capsize=2.3, ms=5.0, lw=1.25)
        a.errorbar(r2.difference, i + 0.17, xerr=[[r2.difference - r2.ci_low], [r2.ci_high - r2.difference]],
                   fmt="D", color=RUST, ecolor=RUST, capsize=2.3, ms=4.5, lw=1.15)
    a.axvline(0.0, lw=0.9, color=GRAY)
    a.set_yticks(ya, genes_a, fontsize=8.8)
    a.invert_yaxis()
    a.set_xlim(-3.5, 3.8)
    a.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    a.set_xlabel("Treatment minus DMSO, log₂ units", fontsize=9.6)
    a.set_title("A.  GSE344995 PiZZ iPSC-HLCs (SAHA or CBZ vs DMSO)", pad=8)
    a.grid(axis="x", alpha=0.16)
    a.plot([], [], "o", color=TEAL, label=f"SAHA vs DMSO ({n_sig_saha:,} sig)")
    a.plot([], [], "D", color=RUST, label=f"CBZ vs DMSO ({n_sig_cbz} full-matrix sig)")
    a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=8.3)

    # Panel B: GSE277810 HepG2 (WT IL-6 24h & APAmut 0h vs WT 0h) + GSE291638 (AATD ZZ vs MM)
    genes_b = ["SERPINA1", "XBP1", "HSPA5", "SERPINB1", "HSP90B1", "LMAN1", "TIMP1", "DDIT3"]
    s_il6 = hl[hl.contrast_id == 7].set_index("gene")
    s_apa = hl[hl.contrast_id == 11].set_index("gene")
    s_neu = hl[hl.contrast_id == 13].set_index("gene")
    yb = np.arange(len(genes_b), dtype=float)
    b_xmin, b_xmax = -3.6, 3.8
    clipped_notes = []
    for i, gene in enumerate(genes_b):
        for offset, df_src, col, mk in [(-0.22, s_il6, NAVY, "o"), (0.0, s_apa, GOLD, "s"), (0.22, s_neu, CRIMSON, "^")]:
            if gene in df_src.index and pd.notna(df_src.loc[gene, "difference"]):
                r = df_src.loc[gene]
                lo = float(r.ci_low)
                hi = float(r.ci_high)
                diff = float(r.difference)
                if hi > b_xmax:
                    # Plot lower whisker and point cleanly, plus explicit right-pointing arrow for upper CI
                    b.errorbar(diff, i + offset, xerr=[[diff - lo], [0.0]],
                               fmt=mk, color=col, ecolor=col, capsize=2.1, ms=4.8, lw=1.2)
                    b.annotate(
                        "", xy=(b_xmax - 0.04, i + offset), xytext=(diff, i + offset),
                        arrowprops={"arrowstyle": "->,head_width=0.22,head_length=0.32", "color": col, "lw": 1.25},
                    )
                    b.text(b_xmax - 0.06, i + offset - 0.10, f"CI to +{hi:.2f}", ha="right", va="bottom",
                           fontsize=7.8, color=col, fontweight="bold")
                    clipped_notes.append(f"{gene} upper 95% CI +{hi:.2f}")
                else:
                    b.errorbar(diff, i + offset, xerr=[[diff - lo], [hi - diff]],
                               fmt=mk, color=col, ecolor=col, capsize=2.1, ms=4.8, lw=1.2)
    b.axvline(0.0, lw=0.9, color=GRAY)
    b.set_yticks(yb, genes_b, fontsize=8.8)
    b.invert_yaxis()
    b.set_xlim(b_xmin, b_xmax)
    b.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    b.set_xlabel("Contrast difference, log₂ units", fontsize=9.6)
    b.set_title("B.  GSE277810 APA & GSE291638 neutrophils", pad=8)
    b.grid(axis="x", alpha=0.16)
    b.plot([], [], "o", color=NAVY, label="GSE277810 WT IL-6 24h vs 0h")
    b.plot([], [], "s", color=GOLD, label="GSE277810 APAmut vs WT 0h")
    b.plot([], [], "^", color=CRIMSON, label="GSE291638 ZZ vs MM")
    b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=8.1)

    # Panel C: GSE337858 SERPINA1 5'UTR/Body liver tissue hypomethylation vs paired plasma cfDNA
    pair_sum = ms[ms.sample_label == "paired_tissue_vs_cfDNA_genomewide_summary"].iloc[0]
    n_tc_pairs = int(pair_sum["n_a"])
    n_lg_pairs = int(pair_sum["n_b"])

    sc = ms[(ms.record == "panel_cpg") & (ms.gene.astype(str).str.contains("SERPINA1"))].copy()
    sc["abs_tc"] = sc["tc_diff_tissue_minus_cfdna"].abs()
    top_sc = sc.sort_values("abs_tc", ascending=False).head(8)
    yc = np.arange(len(top_sc), dtype=float)
    for i, (_, r) in enumerate(top_sc.iterrows()):
        mt, mc_v = float(r.tc_mean_tissue), float(r.tc_mean_cfdna)
        c.plot([mt, mc_v], [i, i], color="#9fb0ba", lw=1.9, zorder=1)
        c.scatter([mt], [i], color=TEAL, s=46, zorder=3)
        c.scatter([mc_v], [i], color=RUST, s=46, zorder=3)
    c_lbls = [
        f"{r.cpg} ({str(r.feature_group).replace('5UTR', '5’UTR').replace('3UTR', '3’UTR')})"
        for _, r in top_sc.iterrows()
    ]
    c.set_yticks(yc, c_lbls, fontsize=8.4)
    c.set_ylim(9.9, -0.6)
    c.set_xlim(0.15, 0.96)
    c.set_xticks([0.2, 0.4, 0.6, 0.8])
    c.set_xlabel(f"Mean methylation β ({n_tc_pairs} matched y3 pairs)", fontsize=9.6)
    c.set_title("C.  GSE337858 SERPINA1 liver vs plasma cfDNA", pad=8)
    c.grid(axis="x", alpha=0.16)
    qc_row = ms[ms.sample_label == "cfDNA_vs_liver_tissue_det_fail_p01"].iloc[0]
    med_cf = float(qc_row.median_a)
    med_lv = float(qc_row.median_b)
    ratio_qc = med_cf / med_lv
    p_qc_str = fmt_sci(float(qc_row.p_value), 2)
    c.text(
        0.50, 0.035,
        f"Probe fail (p > 0.01): cfDNA {med_cf:.2f}% vs liver {med_lv:.3f}% ({ratio_qc:.1f}×; MW p = {p_qc_str})",
        transform=c.transAxes, ha="center", va="bottom", fontsize=7.6, color=INK,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f4f7f8", "edgecolor": "#cbd6dc"},
    )
    c.scatter([], [], color=TEAL, s=40, label="Liver tissue (y3)")
    c.scatter([], [], color=RUST, s=40, label="Matched plasma cfDNA (y3)")
    c.legend(loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2, fontsize=8.3)

    # Panel D: GSE337858 top cross-patient tissue-cfDNA correlated panel CpGs + ALL 7 panel CpGs at q (EPIC) < 0.008
    all_pc = ms[ms.record == "panel_cpg"].copy()
    pc = all_pc.dropna(subset=["tc_cross_patient_r"]).sort_values("tc_cross_patient_r", ascending=False).head(8)
    n_tc_min = int(pc["tc_n_pairs"].min())
    n_tc_max = int(pc["tc_n_pairs"].max())
    yd = np.arange(len(pc), dtype=float)
    d_cols = [FOREST if "ZFP57" in str(g) else NAVY for g in pc.gene]
    d.barh(yd, pc.tc_cross_patient_r, color=d_cols, height=0.58)
    d.set_yticks(yd, [f"{r.gene} · {r.cpg}" for _, r in pc.iterrows()], fontsize=8.4)
    d.set_ylim(10.6, -0.6)
    d.set_xlim(0.0, 0.98)
    d.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    d.set_xlabel(f"Cross-patient Pearson r (liver vs cfDNA, n = {n_tc_min}–{n_tc_max})", fontsize=9.6)
    d.set_title("D.  GSE337858 top tissue–cfDNA concordant CpGs", pad=8)
    d.grid(axis="x", alpha=0.16)
    for i, (_, r) in enumerate(pc.iterrows()):
        d.text(float(r.tc_cross_patient_r) + 0.016, i, f"r = {float(r.tc_cross_patient_r):.3f}", va="center", fontsize=8.1,
               fontweight="bold" if "ZFP57" in str(r.gene) else "normal")

    # Dynamically enumerate ALL panel CpGs meeting lg_q_epic < 0.008
    drift = all_pc[all_pc["lg_q_epic"] < 0.008].sort_values("lg_q_epic")
    n_drift = len(drift)
    by_gene = {}
    for _, dr in drift.iterrows():
        by_gene.setdefault(str(dr["gene"]), []).append(float(dr["lg_diff_followup_minus_baseline"]))
    tokens = []
    for gn, vals in by_gene.items():
        if len(vals) == 1:
            tokens.append(f"{gn} {fmt_signed(vals[0], 3)}")
        else:
            joined = "/".join(fmt_signed(v, 3) for v in vals)
            tokens.append(f"{gn} ({len(vals)}: {joined})")
    line1 = " · ".join(tokens[:3])
    line2 = " · ".join(tokens[3:])
    drift_txt = f"3-yr cfDNA drift (n = {n_lg_pairs}; all {n_drift} panel CpGs, q (EPIC) < 0.008):\n{line1}\n{line2}"
    d.text(
        0.50, 0.02, drift_txt,
        transform=d.transAxes, ha="center", va="bottom", fontsize=7.3, color=INK, linespacing=1.24,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#eef5f3", "edgecolor": "#bdd6cf"},
    )
    d.legend(
        handles=[
            Patch(facecolor=FOREST, label="ZFP57 anchor (PMID 43059419)"),
            Patch(facecolor=NAVY, label="Pre-nominated AATD panel CpGs"),
        ],
        loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2, fontsize=8.2,
    )

    rho_donor = float(ct.loc[2, "sensitivity_spearman_rho"])
    clip_clause = f"; arrow marks GSE291638 {', '.join(clipped_notes)}" if clipped_notes else ""
    save_fig(
        fig,
        "Multi-omic audit across four 2025–2026 human AATD GEO cohorts",
        f"Panels A–B show Welch 95% t intervals in GSE344995 (UKA6 vs UKA4 SAHA ρ = {rho_donor:.3f}), GSE277810 (HepG2 3’UTR APA), and GSE291638 (DESeq2 SF{clip_clause}).\n"
        f"Panels C–D summarize GSE337858 EPIC methylation across {n_tc_pairs} matched y3 liver–cfDNA pairs and {n_lg_pairs} longitudinal y1–y3 plasma cfDNA pairs.",
        "figure2_omics.png",
    )


def figure3_structures():
    summ = read("serpina1_pdb_sasa_summary.csv")
    pock = read("serpina1_pdb_pocket_residues.csv")

    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 6.4), gridspec_kw={"width_ratios": [1.30, 1.0]})
    fig.subplots_adjust(left=0.065, right=0.975, top=0.83, bottom=0.255, wspace=0.48)

    # Panel A: Apo 8PI2 vs Holo 9ZRW BMN 349 burial vs 3T1P domain-swapped trimer burial (including #2 Phe384 & #1 Phe366)
    pos_list = [194, 252, 340, 289, 290, 338, 372, 244, 291, 370, 221, 374, 384, 366]
    lbl_list = ["Trp194", "Phe252", "Ile340", "Pro289", "Lys290", "Leu338", "Phe372", "Tyr244",
                "Leu291", "Phe370", "Met221", "Met374", "Phe384", "Phe366"]
    p8 = pock[pock.entry_key == "8PI2_Apo_C232S"].set_index("mature_position")
    p9 = pock[pock.entry_key == "9ZRW_BMN349"].set_index("mature_position")
    p3 = pock[pock.entry_key == "3T1P_Trimer_asm1"].set_index("mature_position")

    v_apo = [float(p8.loc[p, "free_sasa_960"]) if p in p8.index else 0.0 for p in pos_list]
    v_9zrw = [float(p9.loc[p, "delta_sasa_960"]) if p in p9.index else 0.0 for p in pos_list]
    v_3t1p = [float(p3.loc[p, "delta_sasa_960"]) if p in p3.index else 0.0 for p in pos_list]

    x = np.arange(len(pos_list), dtype=float)
    w = 0.27
    a.bar(x - w, v_apo, width=w, color=PALE_STEEL, edgecolor=STEEL, linewidth=0.5, label="8PI2 apo exposure")
    a.bar(x, v_9zrw, width=w, color=TEAL, label="9ZRW BMN 349 burial")
    a.bar(x + w, v_3t1p, width=w, color=NAVY, label="3T1P trimer burial")
    a.set_xticks(x, lbl_list, rotation=34, ha="right", fontsize=8.6)
    a.set_ylim(0, 168)
    a.set_yticks([0, 40, 80, 120, 160])
    a.set_ylabel("960-point SASA or interface burial (Å²)", fontsize=9.8)
    a.set_title("A.  Cryptic-pocket burial vs 3T1P domain swap", pad=9)
    a.grid(axis="y", alpha=0.16)

    phe366_v = float(p3.loc[366, "delta_sasa_960"])
    phe384_v = float(p3.loc[384, "delta_sasa_960"])
    a.annotate(f"Phe366: #1 trimer\n({phe366_v:.1f} Å²)", xy=(13 + w, phe366_v), xytext=(8.6, 149),
               arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 0.95}, fontsize=8.1, color=NAVY, fontweight="bold")
    a.annotate(f"Phe384: #2 ({phe384_v:.1f} Å²)", xy=(12 + w, phe384_v), xytext=(6.9, 124),
               arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 0.85}, fontsize=7.9, color=NAVY)
    a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, fontsize=8.5)

    # Dynamically compute 9ZRW >1 A2 contact set and overlaps with 3T1P and Fabs
    s9_1 = set(p9[p9.delta_sasa_960 > 1.0].index)
    n_pock_1 = len(s9_1)
    s3_1 = set(p3[p3.delta_sasa_960 > 1.0].index)
    n_ov_trimer = len(s9_1 & s3_1)

    # Panel B: Ligand encapsulation (4 holo crystals) & non-overlapping Fab footprints
    sm = summ.set_index("entry_key")
    keys_b = [
        ("7NPL_Cmpd11", "7NPL cmpd 11 (UKZ)"),
        ("9ZRW_BMN349", "9ZRW BMN 349 (A1C33)"),
        ("7AEL_GSK716", "7AEL GSK716 (R7Z)"),
        ("7NPK_Cmpd3", "7NPK cmpd 3 (UL2)"),
        ("9GGP_2C1_Fab", "9GGP 2C1 Fab"),
        ("9HUD_NonSel_Fab_asm1", "9HUD Fab (asm1)"),
        ("9HUD_NonSel_Fab_asm2", "9HUD Fab (asm2)"),
    ]
    yb = np.arange(len(keys_b), dtype=float)
    vals = [float(sm.loc[k, "delta_sasa_960"]) for k, _ in keys_b]
    b_cols = [FOREST if k == "9ZRW_BMN349" else (TEAL if sm.loc[k, "sasa_mode"] == "ligand_burial" else RUST) for k, _ in keys_b]
    b.barh(yb, vals, color=b_cols, height=0.60)
    b.axhline(3.5, color=GRAY, ls="--", lw=0.85, alpha=0.8)
    b.set_yticks(yb, [lbl for _, lbl in keys_b], fontsize=8.7)
    b.invert_yaxis()
    b.set_xlim(0, 1560)
    b.set_xticks([0, 300, 600, 900, 1200, 1500])
    b.set_xlabel("960-point interface or ligand burial (Å²)", fontsize=9.8)
    b.set_title("B.  Corrector encapsulation & Fab footprints", pad=9)
    b.grid(axis="x", alpha=0.16)

    fab_ovs = []
    lig_pcts = []
    for i, (k, _) in enumerate(keys_b):
        v = vals[i]
        if sm.loc[k, "sasa_mode"] == "ligand_burial":
            pct = float(sm.loc[k, "burial_pct_960"])
            lig_pcts.append(pct)
            pct_str = f"{pct:.2f}%" if k == "9ZRW_BMN349" else f"{pct:.1f}%"
            b.text(v + 18, i, f"{v:.0f} ({pct_str})", va="center", fontsize=8.2,
                   fontweight="bold" if k == "9ZRW_BMN349" else "normal")
        else:
            pf = pock[pock.entry_key == k]
            ov_f = len(s9_1 & set(pf[pf.delta_sasa_960 > 1.0]["mature_position"]))
            fab_ovs.append(ov_f)
            b.text(v + 18, i, f"{v:.0f} Å² ({ov_f} pocket)", va="center", fontsize=8.2)
    max_fab_ov = max(fab_ovs) if fab_ovs else 0
    trimer_val = float(sm.loc["3T1P_Trimer_asm1", "delta_sasa_960"])
    b.text(
        0.99, 0.96, f"3T1P trimer ablation:\n{trimer_val:,.0f} Å²\n({n_ov_trimer}/{n_pock_1} BMN 349 pocket)",
        transform=b.transAxes, ha="right", va="top", fontsize=7.9, color=NAVY,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#eef3f7", "edgecolor": "#c2d0dc"},
    )
    b.legend(
        handles=[
            Patch(facecolor=FOREST, label="BMN 349 focal crystal (9ZRW)"),
            Patch(facecolor=TEAL, label="Other cryptic-pocket correctors"),
            Patch(facecolor=RUST, label=f"Fab epitopes ({max_fab_ov}/{n_pock_1} pocket overlap)"),
        ],
        loc="upper center", bbox_to_anchor=(0.45, -0.20), ncol=2, fontsize=8.2,
    )

    p9_open = float(sm.loc["9ZRW_BMN349", "cryptic_pocket_free_sasa_960"])
    p8_open = float(sm.loc["8PI2_Apo_C232S", "cryptic_pocket_free_sasa_960"])
    p8_abl = float(sm.loc["8PI2_RCL_ablated", "cryptic_pocket_free_sasa_960"])
    save_fig(
        fig,
        "Biological-assembly 960-point SASA forensics across human SERPINA1 structures",
        f"Panel A compares apo M-AAT C232S exposure (8PI2; {p9_open/p8_open:.2f}× raw, {p9_open/p8_abl:.2f}× RCL-ablated opening in 9ZRW) against 9ZRW BMN 349 and 3T1P trimer burial.\n"
        f"Panel B shows ligand burial across four monomeric crystals ({min(lig_pcts):.1f}–{max(lig_pcts):.1f}%) versus non-overlapping Fab epitopes; pocket overlap uses a ΔSASA > 1 Å² contact cutoff ({n_ov_trimer}/{n_pock_1} in 3T1P).",
        "figure3_structures.png",
    )


def _draw_mol(ax, smiles, ref, title):
    mol = Chem.MolFromSmiles(smiles)
    extras = []
    if ref is not None:
        AllChem.GenerateDepictionMatching2DStructure(mol, ref)
        match = mol.GetSubstructMatch(ref, useChirality=True)
        core = set(match)
        extras = [i for i in range(mol.GetNumAtoms()) if i not in core]
    else:
        rdCoordGen.AddCoords(mol)
    drawer = Draw.rdMolDraw2D.MolDraw2DCairo(1200, 960)
    opt = drawer.drawOptions()
    opt.padding = 0.04
    opt.additionalAtomLabelPadding = 0.05
    opt.bondLineWidth = 2.4
    opt.minFontSize = 15
    opt.maxFontSize = 21
    colors = {i: (0.76, 0.91, 0.89) for i in extras}
    if extras:
        Draw.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=extras, highlightAtomColors=colors)
    else:
        Draw.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    ax.imshow(Image.open(BytesIO(drawer.GetDrawingText())))
    ax.set_axis_off()
    ax.set_title(title, loc="center", fontsize=9.4, fontweight="bold", pad=4, color=INK)


def figure4_chemistry():
    d = read("serpina1_compound_candidates.csv")
    order = [
        "vorinostat", "carbamazepine", "alvelestat", "sivelestat",
        "UL2", "R7Z", "UKZ", "A1C33",
        "SERPINA1-OPT-1", "SERPINA1-OPT-2", "SERPINA1-OPT-3",
        "SERPINA1-OPT-4", "SERPINA1-OPT-5", "SERPINA1-OPT-6",
    ]
    labels = {
        "vorinostat": "Vorinostat (SAHA)", "carbamazepine": "Carbamazepine (CBZ)",
        "alvelestat": "Alvelestat (NE inh.)", "sivelestat": "Sivelestat (NE inh.)",
        "UL2": "UL2 (7NPK cmpd 3)", "R7Z": "R7Z (7AEL GSK716)",
        "UKZ": "UKZ (7NPL cmpd 11)", "A1C33": "A1C33 (9ZRW BMN 349)",
        "SERPINA1-OPT-1": "SERPINA1-OPT-1 (2-HOEt)", "SERPINA1-OPT-2": "SERPINA1-OPT-2 (2-MeOEt)",
        "SERPINA1-OPT-3": "SERPINA1-OPT-3 (acetamide)", "SERPINA1-OPT-4": "SERPINA1-OPT-4 (N-Me-acet.)",
        "SERPINA1-OPT-5": "SERPINA1-OPT-5 (acetamidoEt)", "SERPINA1-OPT-6": "SERPINA1-OPT-6 (carboxymethyl)",
    }
    sub = d.set_index("compound").loc[order].reset_index()
    opts = d[d.compound.str.startswith("SERPINA1-OPT-")].copy()
    n_opts = len(opts)
    n_opt_alerts = int((opts["PAINS"] + opts["Brenk"]).sum())
    n_opt_lip = int(opts["lipinski_violations"].sum())
    parent_atom = str(opts["parent_atom"].iloc[0])
    parent_h = str(opts["parent_hydrogen"].iloc[0])
    parent_clear = float(opts["parent_min_clearance_A"].iloc[0])
    parent_sasa = float(opts["parent_bound_sasa_960"].iloc[0])
    parent_clogp = float(sub[sub.compound == "A1C33"].cLogP.iloc[0])

    fig = plt.figure(figsize=(12.6, 9.3))
    gs_top = fig.add_gridspec(1, 2, left=0.20, right=0.965, top=0.905, bottom=0.535, wspace=0.18)
    gs_bot = fig.add_gridspec(1, 3, left=0.04, right=0.965, top=0.415, bottom=0.105, wspace=0.04)
    a = fig.add_subplot(gs_top[0, 0])
    b = fig.add_subplot(gs_top[0, 1])

    y = np.arange(len(sub), dtype=float)
    cols = []
    for c_name in sub.compound:
        if c_name == "A1C33":
            cols.append(FOREST)
        elif c_name.startswith("SERPINA1-OPT"):
            cols.append(TEAL)
        elif c_name in ("R7Z", "UKZ", "UL2"):
            cols.append(NAVY)
        else:
            cols.append(STEEL)

    a.barh(y, sub.cLogP, color=cols, height=0.64)
    a.axvline(parent_clogp, color=FOREST, ls="--", lw=1.0, alpha=0.85)
    a.set_yticks(y, [labels[c_name] for c_name in sub.compound], fontsize=8.6)
    a.invert_yaxis()
    a.set_xlim(0, 5.25)
    a.set_xticks([0, 1, 2, 3, 4, 5])
    a.set_xlabel("Calculated cLogP (Wildman–Crippen)", fontsize=9.6)
    a.set_title("A.  Lipophilicity across comparators & N14 analogs", pad=8)
    a.grid(axis="x", alpha=0.16)
    for i, v in enumerate(sub.cLogP):
        fv = float(v)
        if parent_clogp - 0.50 < fv < parent_clogp - 0.05:
            # Place label neatly inside bar right edge when bar ends just left of the parent dashed line
            a.text(fv - 0.08, i, f"{fv:.2f}", va="center", ha="right", fontsize=8.0, color="white", fontweight="bold")
        else:
            a.text(fv + 0.08, i, f"{fv:.2f}", va="center", fontsize=8.1)

    b.barh(y, sub.TPSA, color=cols, height=0.64)
    b.axvline(140.0, color=RUST, ls=":", lw=1.1, alpha=0.9)
    b.set_yticks(y, [""] * len(sub))
    b.invert_yaxis()
    b.set_xlim(0, 212)
    b.set_xticks([0, 40, 80, 120, 160, 200])
    b.set_xlabel("Topological polar surface area, TPSA (Å²)", fontsize=9.6)
    b.set_title(f"B.  Polar surface area ({n_opt_alerts} alerts for OPT-1–{n_opts})", pad=8)
    b.grid(axis="x", alpha=0.16)
    for i, (_, r) in enumerate(sub.iterrows()):
        tpsa = float(r.TPSA)
        chg = float(r.mean_charge_pH74)
        if abs(chg) >= 0.5:
            chg_txt = f"(charge {chg:+.1f})".replace("-", "−")
            if tpsa < 135.0 and tpsa + 42.0 > 136.0:
                # Place TPSA inside bar right edge and charge cleanly right of bar, both clear of the 140 A2 dotted line
                b.text(tpsa - 3.0, i, f"{tpsa:.1f}", va="center", ha="right", fontsize=8.0, color="white", fontweight="bold")
                b.text(143.5, i, chg_txt, va="center", ha="left", fontsize=8.0, color=INK)
            else:
                x_pos = max(tpsa + 3.0, 143.5) if tpsa >= 135.0 else tpsa + 3.0
                b.text(x_pos, i, f"{tpsa:.1f} {chg_txt}", va="center", fontsize=8.0, color=INK)
        else:
            b.text(tpsa + 3.0, i, f"{tpsa:.1f}", va="center", fontsize=8.0, color=INK)

    # Panel C: 3-column RDKit 2D depictions
    parent = d[d.compound == "A1C33"].iloc[0]
    opt3 = d[d.compound == "SERPINA1-OPT-3"].iloc[0]
    opt6 = d[d.compound == "SERPINA1-OPT-6"].iloc[0]
    opt6_chg = f"{float(opt6.mean_charge_pH74):+.2f}".replace("-", "−")
    ref_mol = Chem.MolFromSmiles(parent.smiles)
    rdCoordGen.AddCoords(ref_mol)

    c1 = fig.add_subplot(gs_bot[0, 0])
    c2 = fig.add_subplot(gs_bot[0, 1])
    c3 = fig.add_subplot(gs_bot[0, 2])
    _draw_mol(c1, parent.smiles, None, f"C1. A1C33 (BMN 349 parent)\nMW {parent.MW:.1f} · cLogP {parent.cLogP:.2f} · TPSA {parent.TPSA:.1f}")
    _draw_mol(c2, opt3.smiles, ref_mol, f"C2. SERPINA1-OPT-3 (N14 acetamide)\nMW {opt3.MW:.1f} · cLogP {opt3.cLogP:.2f} · TPSA {opt3.TPSA:.1f}")
    _draw_mol(c3, opt6.smiles, ref_mol, f"C3. SERPINA1-OPT-6 (N14 carboxymethyl)\nMW {opt6.MW:.1f} · cLogP {opt6.cLogP:.2f} · charge {opt6_chg}")

    fig.legend(
        handles=[
            Patch(facecolor=STEEL, label="Clinical / literature comparators"),
            Patch(facecolor=NAVY, label="Earlier AAT crystal correctors"),
            Patch(facecolor=FOREST, label="BMN 349 parent (PDB 9ZRW)"),
            Patch(facecolor=TEAL, label=f"N14 polar substitutions (OPT-1–{n_opts})"),
            Line2D([0], [0], color=FOREST, ls="--", lw=1.2, label=f"Parent cLogP ({parent_clogp:.2f})"),
            Line2D([0], [0], color=RUST, ls=":", lw=1.3, label="TPSA 140 Å² threshold"),
        ],
        loc="lower center", bbox_to_anchor=(0.51, 0.048), ncol=3, fontsize=8.3,
    )
    save_fig(
        fig,
        "Calculated descriptors and 2D structures for BMN 349 (A1C33) N14 substitutions",
        f"All {n_opts} SERPINA1-OPT analogs attach to 2-oxoindoline {parent_atom}–{parent_h} (sole passing polar ray in PDB 9ZRW; clearance {parent_clear:.2f} Å, bound SASA {parent_sasa:.2f} Å²),\n"
        f"preserving (1S,2R) stereochemistry with MW < 500, {n_opt_lip} Lipinski violations, and {n_opt_alerts} PAINS/Brenk alerts. Structures are computational graph edits, not assayed leads.",
        "figure4_chemistry.png",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int, default=[1, 2, 3, 4])
    args = ap.parse_args()
    if 1 in args.only:
        figure1_associations()
    if 2 in args.only:
        figure2_omics()
    if 3 in args.only:
        figure3_structures()
    if 4 in args.only:
        figure4_chemistry()
    print("Generated requested figures:", args.only)


if __name__ == "__main__":
    main()
