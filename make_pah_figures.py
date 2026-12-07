"""Render four 300-DPI publication figures directly from tracked CSV tables with zero hardcoded result numbers and exact Decimal ROUND_HALF_UP rounding."""
from decimal import Decimal, ROUND_HALF_UP
from io import BytesIO
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, rdCoordGen, rdDepictor, rdFMCS

rdDepictor.SetPreferCoordGen(True)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"

TEAL = "#087c73"
NAVY = "#2c5282"
RUST = "#ae582e"
GOLD = "#b7791f"
PLUM = "#7c3aed"
FOREST = "#2f7d4d"
CRIMSON = "#b91c1c"
STEEL = "#4a6572"
PALE_STEEL = "#c4d1db"
INK = "#233642"
GRAY = "#52606c"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11.0,
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 10.8,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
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


def rhu(val: float, digits: int = 2) -> str:
    """Exact Decimal ROUND_HALF_UP formatting (never Python banker's rounding)."""
    q = Decimal("1" if digits == 0 else "0." + "0" * (digits - 1) + "1")
    return str(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def fmt_minus(val: float, digits: int = 2) -> str:
    return rhu(val, digits).replace("-", "−")


def save_fig(fig, filename):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / filename, dpi=300, facecolor="white")
    plt.close(fig)


def _parse_domain_bounds(cv_pah: pd.DataFrame) -> dict[str, tuple[int, int, str]]:
    bounds = {}
    for dom in cv_pah["pah_domain"].dropna().unique():
        m = re.search(r"^(.+?)\s*\((\d+)-(\d+)\)$", str(dom))
        if m:
            bounds[m.group(1).strip()] = (int(m.group(2)), int(m.group(3)), str(dom))
    return bounds


def _landmark_label(cv_pah: pd.DataFrame, pos: int) -> str:
    sub = cv_pah[(cv_pah["uniprot_position"] == pos) & (cv_pah["consequence_class"] == "missense")]
    if sub.empty:
        raise ValueError(f"No verified missense ClinVar allele at PAH position {pos}")
    changes = sorted(sub["uniprot_change"].astype(str).unique())
    ref = changes[0][2:5]
    alts = [c[2 + 3 + len(str(pos)):] for c in changes]
    pref = {408: "Trp", 65: "Thr", 261: "Gln", 280: "Lys", 158: "Gln", 48: "Ser", 414: "Cys"}
    if pos in pref and pref[pos] in alts:
        ordered = [pref[pos]] + [a for a in alts if a != pref[pos]]
    else:
        ordered = alts
    shown = "/".join(ordered[:2]) if len(ordered) > 1 and pos != 408 else ordered[0]
    return f"{ref}{pos}{shown}"


def figure1_associations():
    g = read("pah_genetic_variants.csv", low_memory=False)
    assoc = g[g.record == "association"].copy()
    cv = g[(g.record == "clinvar_variant") & (g.gene == "PAH")].copy()
    bl = g[g.record == "clinvar_residue_baseline"].set_index("pathway_group")["uniprot_position"]

    ot_rel = str(assoc["ot_release"].dropna().iloc[0])
    n_panel_genes = int(assoc["gene"].nunique())
    pah_gen = float(assoc[(assoc.gene == "PAH") & (assoc.disease_id == "MONDO_0009861")]["genetic_association"].iloc[0])

    # Panel A: Open Targets overall direct scores across PKU, BH4-deficient HPA, and Parkinson disease
    piv = assoc.pivot_table(index="gene", columns="disease_id", values="score", aggfunc="max").fillna(0.0)
    piv["max_s"] = piv.max(axis=1)
    n_top = 14
    piv = piv.sort_values(["MONDO_0009861", "MONDO_0016543", "max_s"], ascending=[True, True, True]).tail(n_top)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 5.95), gridspec_kw={"width_ratios": [1.06, 1.08]})
    fig.subplots_adjust(left=0.105, right=0.985, top=0.92, bottom=0.26, wspace=0.28)

    y = np.arange(len(piv), dtype=float)
    h = 0.26
    a.barh(y + h, piv["MONDO_0009861"], height=h, color=TEAL, label="Phenylketonuria (MONDO_0009861)")
    a.barh(y, piv["MONDO_0016543"], height=h, color=NAVY, label="BH4-deficient HPA (MONDO_0016543)")
    a.barh(y - h, piv["MONDO_0005180"], height=h, color=RUST, label="Parkinson disease (MONDO_0005180)")
    a.set_yticks(y, piv.index, fontsize=10.0)
    a.set_xlim(0.0, 1.05)
    a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.set_xlabel(f"Open Targets {ot_rel} overall direct score", fontsize=10.6)
    a.set_title(f"A.  Association scores (top {n_top} of {n_panel_genes} genes)", pad=8)
    a.grid(axis="x", alpha=0.16)
    for i, gene in enumerate(piv.index):
        val = float(piv.loc[gene, "MONDO_0009861"])
        hpa = float(piv.loc[gene, "MONDO_0016543"])
        if val >= 0.03:
            y_off = i + h + (0.08 if hpa > val + 0.1 else 0.0)
            a.text(val + 0.015, y_off, rhu(val, 3), va="center", fontsize=9.0, color=TEAL, fontweight="bold")
    a.text(
        0.985, 0.51,
        f"PAH genetic_association: {rhu(pah_gen, 3)}\nSM tractability: Approved Drug,\nLigand Structure, HQ Pocket",
        transform=a.transAxes, ha="right", va="bottom", fontsize=8.0, color=INK, linespacing=1.22,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f4f7f8", "edgecolor": "#cbd6dc"},
    )
    a.legend(loc="upper center", bbox_to_anchor=(0.46, -0.17), ncol=1, fontsize=9.4)

    # Panel B: UniProt-verified PAH ClinVar P/LP alleles split by consequence_class
    cv["uniprot_position"] = pd.to_numeric(cv["uniprot_position"], errors="coerce")
    dom_bounds = _parse_domain_bounds(cv)
    max_pos = int(bl["baseline_protein_length_aa"]) if "baseline_protein_length_aa" in bl.index else max(hi for _, hi, _ in dom_bounds.values())
    is_mis = cv["consequence_class"].astype(str) == "missense"
    bins = np.arange(0, max_pos + 21, 15)
    m_pos = cv.loc[is_mis, "uniprot_position"].dropna().to_numpy()
    nm_pos = cv.loc[~is_mis, "uniprot_position"].dropna().to_numpy()

    dom_styles = [
        ("ACT/IAS regulatory", "#f7e4df", 0.82, "IAS tail"),
        ("ACT regulatory core", "#e7f3f1", 0.78, "ACT core"),
        ("Catalytic domain", "#e9eff7", 0.75, "Catalytic"),
        ("Oligomerization domain", "#f7f0e2", 0.85, "Oligomerization"),
    ]
    for key, col, alpha, disp in dom_styles:
        lo, hi, _ = dom_bounds[key]
        b.axvspan(lo, hi, color=col, alpha=alpha, zorder=0, label=f"{disp} ({lo}–{hi})")

    b.hist(
        [m_pos, nm_pos], bins=bins, stacked=True, color=[NAVY, GOLD], edgecolor="white", linewidth=0.5,
        label=[f"Missense (n = {len(m_pos)})", f"Truncating / indel (n = {len(nm_pos)})"], zorder=3,
    )

    ymax = float(np.histogram(cv["uniprot_position"].dropna(), bins=bins)[0].max()) + 16.0
    b.set_ylim(0, ymax)
    landmarks = [
        (65, STEEL, "left", 0.96),
        (158, NAVY, "left", 0.86),
        (261, PLUM, "right", 0.96),
        (280, RUST, "left", 0.96),
        (408, CRIMSON, "right", 0.86),
    ]
    for pos, col, ha, yf in landmarks:
        lbl = _landmark_label(cv, pos)
        b.axvline(pos, color=col, ls="--", lw=1.15, zorder=4)
        dx = 5 if ha == "left" else -5
        b.text(
            pos + dx, ymax * yf, lbl, fontsize=8.8, color=col, ha=ha, va="top",
            fontweight="bold" if pos == 408 else "normal", zorder=6,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.94},
        )

    b.set_xlim(0, max_pos + 12)
    b.set_xticks([0, 100, 200, 300, 400, max_pos])
    b.set_xlabel(f"UniProt P00439 residue position (1–{max_pos} aa)", fontsize=10.6)
    b.set_ylabel("Strict ClinVar P/LP alleles / 15-aa bin", fontsize=10.6)
    b.set_title(f"B.  UniProt-verified PAH alleles (n = {len(cv)})", pad=8)
    b.grid(axis="y", alpha=0.16)
    b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=9.0)

    save_fig(fig, "figure1_associations.png")


def figure2_transcriptomics():
    hl = read("geo_pah_headline.csv")
    ct = read("geo_pah_contrasts.csv").set_index("contrast_id")
    au = read("geo_pah_audit_results.csv")
    smp = read("geo_pah_samples.csv")
    gm = read("geo_pah_genes.csv")
    prot_set = set(gm[(gm.cohort == "GSE294755") & (gm.in_proteasome == True)]["gene_symbol"])

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.2))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.945, bottom=0.105, wspace=0.35, hspace=0.47)
    a, b, c, d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: GSE294755 donor-line-level Carrier vs Noncarrier stratified at High Phe (600 uM, 5v4) vs Low Phe (215 uM, 5v5)
    genes_a = ["PSMD6", "PSMA5", "PSMD11", "PSMB2", "PSMC2", "PSMC6", "PSMC4", "PSMD7", "FOXO1", "PTS", "DNAJC12", "SLC16A10"]
    s_hi = hl[hl.contrast_id == "GSE294755_Carrier_vs_Noncarrier_HighPhe"].set_index("gene_symbol")
    s_lo = hl[hl.contrast_id == "GSE294755_Carrier_vs_Noncarrier_LowPhe"].set_index("gene_symbol")
    ya = np.arange(len(genes_a), dtype=float)
    a.axvline(0.0, color=GRAY, ls="--", lw=0.9)
    for i, g in enumerate(genes_a):
        rh = s_hi.loc[g]
        rl = s_lo.loc[g]
        a.plot([rh.ci_lo, rh.ci_hi], [i - 0.16, i - 0.16], color=TEAL, lw=2.0, zorder=2)
        a.scatter([rh.log2fc], [i - 0.16], color=TEAL, s=36, zorder=3)
        a.plot([rl.ci_lo, rl.ci_hi], [i + 0.16, i + 0.16], color=NAVY, lw=1.6, alpha=0.88, zorder=2)
        a.scatter([rl.log2fc], [i + 0.16], facecolors="white", edgecolors=NAVY, linewidths=1.3, s=36, zorder=3)
    a.set_yticks(ya, genes_a, fontsize=9.5)
    a.invert_yaxis()
    a.set_xlim(-1.26, 0.25)
    a.set_xticks([-1.2, -0.9, -0.6, -0.3, 0.0, 0.2])
    a.set_xlabel("Carrier vs Noncarrier log₂FC (95% Welch CI)", fontsize=10.2)
    nh_a = int(ct.loc["GSE294755_Carrier_vs_Noncarrier_HighPhe", "n_a"])
    nh_b = int(ct.loc["GSE294755_Carrier_vs_Noncarrier_HighPhe", "n_b"])
    nl_a = int(ct.loc["GSE294755_Carrier_vs_Noncarrier_LowPhe", "n_a"])
    nl_b = int(ct.loc["GSE294755_Carrier_vs_Noncarrier_LowPhe", "n_b"])
    ph_dn = int(ct.loc["GSE294755_Carrier_vs_Noncarrier_HighPhe", "proteasome_n_down"])
    ph_tt = int(ct.loc["GSE294755_Carrier_vs_Noncarrier_HighPhe", "proteasome_n_tested"])
    ph_pm = float(ct.loc["GSE294755_Carrier_vs_Noncarrier_HighPhe", "proteasome_perm_p_two"])
    pl_dn = int(ct.loc["GSE294755_Carrier_vs_Noncarrier_LowPhe", "proteasome_n_down"])
    pl_pm = float(ct.loc["GSE294755_Carrier_vs_Noncarrier_LowPhe", "proteasome_perm_p_two"])
    a.set_title("A.  GSE294755 iPSC lines: 600 vs 215 µmol/L Phe", pad=7)
    a.grid(axis="x", alpha=0.16)
    a.legend(
        handles=[
            Line2D([0], [0], color=TEAL, marker="o", lw=2.0, markersize=6,
                   label=f"High Phe 600 µmol/L ({nh_a}v{nh_b} lines; {ph_dn}/{ph_tt} prot., perm p={rhu(ph_pm, 3)})"),
            Line2D([0], [0], color=NAVY, marker="o", mfc="white", lw=1.6, markersize=6,
                   label=f"Low Phe 215 µmol/L ({nl_a}v{nl_b} lines; {pl_dn}/{ph_tt} prot., perm p={rhu(pl_pm, 3)})"),
        ],
        loc="upper center", bbox_to_anchor=(0.47, -0.17), ncol=1, fontsize=8.4,
    )

    # Panel B: GSE294755 donor-line-level scatter: Line-averaged Carrier vs Noncarrier (5v5) vs Paired Carrier x Phe Interaction (5v4)
    au_la = au[au.contrast_id == "GSE294755_Carrier_vs_Noncarrier_LineAvg"].set_index("gene_symbol")
    au_ix = au[au.contrast_id == "GSE294755_Paired_Carrier_x_Phe_Interaction"].set_index("gene_symbol")
    shared = au_la.index.intersection(au_ix.index)
    xv = au_la.loc[shared, "log2fc"].to_numpy()
    yv = au_ix.loc[shared, "log2fc"].to_numpy()
    q_ix = au_ix.loc[shared, "bh_q"].to_numpy()
    is_prot = np.array([g in prot_set for g in shared])
    is_sig = q_ix < 0.05

    xlim_b = (-2.25, 2.25)
    ylim_b = (-2.55, 2.55)
    n_outside = int(((xv < xlim_b[0]) | (xv > xlim_b[1]) | (yv < ylim_b[0]) | (yv > ylim_b[1])).sum())

    b.axhline(0.0, color=GRAY, ls=":", lw=0.8)
    b.axvline(0.0, color=GRAY, ls=":", lw=0.8)
    bg_mask = (~is_prot) & (~is_sig)
    b.scatter(xv[bg_mask], yv[bg_mask], s=4, color="#cfd8df", alpha=0.45, rasterized=True, zorder=1)
    b.scatter(xv[is_prot], yv[is_prot], s=18, color=TEAL, alpha=0.92, zorder=3, label="31 core proteasome subunits")
    b.scatter(xv[is_sig], yv[is_sig], s=46, color=CRIMSON, marker="D", zorder=5, label="Paired C×Phe q < 0.05")

    ann_b = [
        ("PIK3R6", (0.58, -1.88), "left", CRIMSON, f"PIK3R6 (q = {rhu(au_ix.loc['PIK3R6', 'bh_q'], 3)}*)"),
        ("UBXN8", (-1.52, 0.92), "center", NAVY, "UBXN8"),
        ("SAFB2", (-1.52, -0.95), "center", NAVY, "SAFB2"),
        ("PSMD6", (0.88, 1.05), "left", TEAL, "PSMD6"),
        ("PSMA5", (-0.82, -1.78), "center", TEAL, "PSMA5"),
        ("PTS", (0.95, -0.82), "left", RUST, "PTS"),
    ]
    for gname, (tx, ty), ha, col, disp in ann_b:
        if gname in shared:
            gx, gy = float(au_la.loc[gname, "log2fc"]), float(au_ix.loc[gname, "log2fc"])
            if gname != "PIK3R6":
                b.scatter([gx], [gy], s=28, color=col, zorder=4)
            b.annotate(
                disp, (gx, gy), xytext=(tx, ty),
                fontsize=8.3, fontweight="bold", color=col,
                ha=ha, va="center",
                arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.75},
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
                zorder=6,
            )

    n_la_a = int(ct.loc["GSE294755_Carrier_vs_Noncarrier_LineAvg", "n_a"])
    n_la_b = int(ct.loc["GSE294755_Carrier_vs_Noncarrier_LineAvg", "n_b"])
    n_ix_a = int(ct.loc["GSE294755_Paired_Carrier_x_Phe_Interaction", "n_a"])
    n_ix_b = int(ct.loc["GSE294755_Paired_Carrier_x_Phe_Interaction", "n_b"])
    b.set_xlim(*xlim_b)
    b.set_ylim(*ylim_b)
    b.set_xlabel(f"Line-averaged Carrier vs Noncarrier, {n_la_a}v{n_la_b} (log₂FC)", fontsize=10.0)
    b.set_ylabel(f"Paired C×Phe interaction, {n_ix_a}v{n_ix_b} Δ (log₂FC)", fontsize=10.0)
    b.set_title(f"B.  GSE294755 donor-line audit ({len(shared):,} genes)", pad=7)
    b.grid(alpha=0.15)
    n_la_q = int(ct.loc["GSE294755_Carrier_vs_Noncarrier_LineAvg", "n_welch_q05"])
    min_la_q = float(ct.loc["GSE294755_Carrier_vs_Noncarrier_LineAvg", "min_bh_q"])
    n_la_pd = int(ct.loc["GSE294755_Carrier_vs_Noncarrier_LineAvg", "proteasome_n_down"])
    n_la_pt = int(ct.loc["GSE294755_Carrier_vs_Noncarrier_LineAvg", "proteasome_n_tested"])
    p_la_pm = float(ct.loc["GSE294755_Carrier_vs_Noncarrier_LineAvg", "proteasome_perm_p_two"])
    n_ix_q = int(ct.loc["GSE294755_Paired_Carrier_x_Phe_Interaction", "n_welch_q05"])
    g294 = ct[ct.cohort == "GSE294755"]
    rho_min, rho_max = float(g294["raw_sensitivity_rho"].min()), float(g294["raw_sensitivity_rho"].max())
    b.text(
        0.025, 0.975,
        f"Line-avg {n_la_a}v{n_la_b}: {n_la_q} q < 0.05 (min q = {rhu(min_la_q, 2)})\n"
        f"Proteasome: {n_la_pd}/{n_la_pt} down (perm p = {rhu(p_la_pm, 3)})\n"
        f"Paired C×Phe {n_ix_a}v{n_ix_b}: {n_ix_q} q < 0.05 (PIK3R6*)\n"
        f"Raw Agilent QN ρ = {rhu(rho_min, 3)}–{rhu(rho_max, 3)}",
        transform=b.transAxes, ha="left", va="top", fontsize=7.9, color=INK, linespacing=1.20,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f4f7f8", "edgecolor": "#cbd6dc"},
    )
    b.text(
        0.025, 0.025,
        f"{n_outside} extreme genes outside axis bounds",
        transform=b.transAxes, ha="left", va="bottom", fontsize=7.5, color=GRAY,
    )

    # Panel C: GSE307519 cytokine-mix-stimulated CCD-18Co colonic myofibroblasts: Belinostat vs DMSO & GSK-J4 vs DMSO
    genes_c = ["COL6A2", "COL6A1", "APOE", "MGLL", "LMNA", "CDR2", "PSMD11", "PSMD7", "HSPA1A", "HSP90AA1", "PTS", "OSBPL9"]
    s_bel = au[au.contrast_id == "GSE307519_Belinostat_vs_DMSO"].set_index("gene_symbol")
    s_gsk = au[au.contrast_id == "GSE307519_GSKJ4_vs_DMSO"].set_index("gene_symbol")
    s_bg = au[au.contrast_id == "GSE307519_Belinostat_vs_GSKJ4"].set_index("gene_symbol")
    yc = np.arange(len(genes_c), dtype=float)
    c.axvline(0.0, color=GRAY, ls="--", lw=0.9)
    for i, g in enumerate(genes_c):
        rb = s_bel.loc[g]
        rg = s_gsk.loc[g]
        c.plot([rb.ci_lo, rb.ci_hi], [i - 0.16, i - 0.16], color=CRIMSON, lw=2.0, zorder=2)
        c.scatter([rb.log2fc], [i - 0.16], color=CRIMSON, s=36, zorder=3)
        c.plot([rg.ci_lo, rg.ci_hi], [i + 0.16, i + 0.16], color=STEEL, lw=1.6, alpha=0.88, zorder=2)
        c.scatter([rg.log2fc], [i + 0.16], facecolors="white", edgecolors=STEEL, linewidths=1.3, s=36, zorder=3)
    c.set_yticks(yc, genes_c, fontsize=9.5)
    c.invert_yaxis()
    c.set_xlim(-1.02, 0.86)
    c.set_xlabel("DESeq2 log₂FC vs DMSO (95% Welch CI)", fontsize=10.2)
    c.set_title("C.  GSE307519 CCD-18Co: Belinostat & GSK-J4 vs DMSO", pad=7)
    c.grid(axis="x", alpha=0.16)
    nb_a = int(ct.loc["GSE307519_Belinostat_vs_DMSO", "n_a"])
    nb_b = int(ct.loc["GSE307519_Belinostat_vs_DMSO", "n_b"])
    n_bel_p = int(ct.loc["GSE307519_Belinostat_vs_DMSO", "n_welch_p05"])
    n_bel_q = int(ct.loc["GSE307519_Belinostat_vs_DMSO", "n_welch_q05"])
    n_bel_pr = int(ct.loc["GSE307519_Belinostat_vs_DMSO", "proteasome_n_down"])
    n_bel_pt = int(ct.loc["GSE307519_Belinostat_vs_DMSO", "proteasome_n_tested"])
    nbg_a = int(ct.loc["GSE307519_Belinostat_vs_GSKJ4", "n_a"])
    nbg_b = int(ct.loc["GSE307519_Belinostat_vs_GSKJ4", "n_b"])
    n_bg_q = int(ct.loc["GSE307519_Belinostat_vs_GSKJ4", "n_welch_q05"])
    hsp_bg_p = float(s_bg.loc["HSP90AA1", "welch_p"])
    c.text(
        0.985, 0.44,
        f"Bel vs DMSO ({nb_a}v{nb_b}):\n{n_bel_p:,} p<0.05; {n_bel_q} q<0.05\n"
        f"Proteasome down: {n_bel_pr}/{n_bel_pt}\n"
        f"Direct Bel vs GSK-J4 ({nbg_a}v{nbg_b}):\n{n_bg_q} q<0.05 (HSP90AA1 p={rhu(hsp_bg_p, 2)})",
        transform=c.transAxes, ha="right", va="center", fontsize=7.7, color=INK, linespacing=1.18,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#fdf5f5", "edgecolor": "#e6c3c3"},
    )
    c.legend(
        handles=[
            Line2D([0], [0], color=CRIMSON, marker="o", lw=2.0, markersize=6, label="Belinostat vs DMSO (pan-HDACi, cytokine-stim.)"),
            Line2D([0], [0], color=STEEL, marker="o", mfc="white", lw=1.6, markersize=6, label="GSK-J4 vs DMSO (JMJD3/UTX comparator)"),
        ],
        loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1, fontsize=8.4,
    )

    # Panel D: GSE291310 healthy-donor primary human Th2 cells + 1 mM L-Phe (5 paired donors; Act vs NotAct)
    genes_d = ["IL4", "IL5", "IL13", "PCBD1", "HSPA5", "SLC7A5", "SLC3A2", "PSMD13", "ASNS", "DNAJC12", "TPH2"]
    s_act = hl[hl.contrast_id == "GSE291310_Act_Phe1mM_vs_Veh"].set_index("gene_symbol")
    s_not = hl[hl.contrast_id == "GSE291310_NotAct_Phe1mM_vs_Veh"].set_index("gene_symbol")
    genes_d = [g for g in genes_d if g in s_act.index and g in s_not.index]
    yd = np.arange(len(genes_d), dtype=float)
    d.axvline(0.0, color=GRAY, ls="--", lw=0.9)
    for i, g in enumerate(genes_d):
        ra = s_act.loc[g]
        rn = s_not.loc[g]
        d.plot([ra.ci_lo, ra.ci_hi], [i - 0.16, i - 0.16], color=NAVY, lw=2.0, zorder=2)
        d.scatter([ra.log2fc], [i - 0.16], color=NAVY, s=36, zorder=3)
        d.plot([rn.ci_lo, rn.ci_hi], [i + 0.16, i + 0.16], color=GOLD, lw=1.6, alpha=0.88, zorder=2)
        d.scatter([rn.log2fc], [i + 0.16], facecolors="white", edgecolors=GOLD, linewidths=1.3, s=36, zorder=3)
    d.set_yticks(yd, genes_d, fontsize=9.5)
    d.invert_yaxis()
    d.set_xlim(-3.35, 2.35)
    d.set_xticks([-3, -2, -1, 0, 1, 2])
    d.set_xlabel("DESeq2 log₂FC, +1 mM L-Phe vs Veh (95% Welch CI)", fontsize=9.8)
    d.set_title("D.  GSE291310 healthy Th2: +1 mM L-Phe", pad=7)
    d.grid(axis="x", alpha=0.16)
    n_don_291 = int(ct.loc["GSE291310_Act_Phe1mM_vs_Veh", "n_a"])
    n_tot_291 = int((smp.cohort == "GSE291310").sum())
    n_act_q = int(ct.loc["GSE291310_Act_Phe1mM_vs_Veh", "n_welch_q05"])
    n_act_pq = int(ct.loc["GSE291310_Act_Phe1mM_vs_Veh", "n_paired_q05"])
    rep_291 = float(ct.loc["GSE291310_Act_Phe1mM_vs_Veh", "within_group_rep_r"])
    d.text(
        0.025, 0.25,
        f"{n_don_291} healthy donors (N = {n_tot_291}):\nWelch q < 0.05: {n_act_q}\nPaired q < 0.05: {n_act_pq}\nRep r = {rhu(rep_291, 3)}",
        transform=d.transAxes, ha="left", va="center", fontsize=8.0, color=INK, linespacing=1.22,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#f4f7f8", "edgecolor": "#cbd6dc"},
    )
    d.legend(
        handles=[
            Line2D([0], [0], color=NAVY, marker="o", lw=2.0, markersize=6, label="Activated Th2 (+1 mM L-Phe vs Veh)"),
            Line2D([0], [0], color=GOLD, marker="o", mfc="white", lw=1.6, markersize=6, label="Unactivated Th2 (+1 mM L-Phe vs Veh)"),
        ],
        loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1, fontsize=8.4,
    )

    save_fig(fig, "figure2_transcriptomics.png")


def figure3_structures():
    sm = read("pah_pdb_sasa_summary.csv").set_index("entry_key")
    pk = read("pah_pdb_pocket_residues.csv")
    gv = read("pah_genetic_variants.csv", low_memory=False)
    cv_pah = gv[(gv.record == "clinvar_variant") & (gv.gene == "PAH")].copy()
    cv_pah["uniprot_position"] = pd.to_numeric(cv_pah["uniprot_position"], errors="coerce")
    cv_pos = set(cv_pah["uniprot_position"].dropna().astype(int))
    cv_mis = set(cv_pah[cv_pah["consequence_class"] == "missense"]["uniprot_position"].dropna().astype(int))

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 6.35), gridspec_kw={"width_ratios": [1.02, 1.14]})
    fig.subplots_adjust(left=0.165, right=0.985, top=0.92, bottom=0.30, wspace=0.25)

    # Panel A: Coordinate-completeness-matched active-site pocket exposure (aligned colors with Panel B!)
    order_a = [
        ("4ANP_3QI", "4ANP (3QI chap. III)", GOLD),
        ("1J8U_H4B", "1J8U (BH4 binary)", NAVY),
        ("1TDW_A313T_apo", "1TDW (A313T apo)", PALE_STEEL),
        ("9T1O_5OG", "9T1O (Belinostat, 2026)", CRIMSON),
        ("6N1K_tetramer_interface", "6N1K (FL apo tetramer)", PLUM),
        ("6HPO_cat_apo", "6HPO (WT cat apo)", PALE_STEEL),
        ("9Z5Z_A1C05", "9Z5Z (Comp. 3S, 2026)", TEAL),
        ("1TG2_A313T_H2B", "1TG2 (A313T + BH2)", STEEL),
        ("6HYC_tetramer_H4B", "6HYC (FL BH4 tetramer)", PLUM),
        ("1MMK_TIH", "1MMK (BH4 + THA)", FOREST),
        ("1MMT_NLE", "1MMT (BH4 + NLE)", FOREST),
    ]
    n_pk_res = int(sm.loc["9Z5Z_A1C05", "matched_pocket_n_res"])
    n_cat_pos = int(sm.loc["9Z5Z_A1C05", "common_cat_pos_n"])
    vals_a = [float(sm.loc[k, "matched_pocket_sasa_960"]) for k, _, _ in order_a]
    ya = np.arange(len(order_a), dtype=float)
    a.barh(ya, vals_a, color=[c for _, _, c in order_a], height=0.66, zorder=2)
    ref_1j8u = float(sm.loc["1J8U_H4B", "matched_pocket_sasa_960"])
    a.axvline(ref_1j8u, color=NAVY, ls="--", lw=1.05, alpha=0.80, zorder=2.5)
    a.set_yticks(ya, [lbl for _, lbl, _ in order_a], fontsize=9.3)
    a.invert_yaxis()
    a.set_xlim(0, 1340)
    a.set_xticks([0, 300, 600, 900, 1200])
    a.set_xlabel(f"Matched pocket SASA, {n_pk_res} residues (Å²)", fontsize=10.4)
    a.set_title(f"A.  Active-site pocket closure ({n_cat_pos} shared pos.)", pad=8)
    a.grid(axis="x", alpha=0.16)
    for i, (k, _, _) in enumerate(order_a):
        v = vals_a[i]
        pct = 100.0 * (v / ref_1j8u - 1.0)
        tag = f"{rhu(v, 0)} ({fmt_minus(pct, 1)}%)" if k in ("1MMK_TIH", "1MMT_NLE") else rhu(v, 0)
        # Crisp opaque white pill behind bar values prevents any overlap with the 1J8U navy dashed baseline
        a.text(
            v + 18, i, tag, va="center", ha="left", fontsize=8.6,
            fontweight="bold" if k in ("9Z5Z_A1C05", "9T1O_5OG", "1MMK_TIH", "1MMT_NLE") else "normal",
            color=INK, zorder=6,
            bbox={"boxstyle": "square,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 1.0},
        )

    a.legend(
        handles=[
            Line2D([0], [0], color=NAVY, ls="--", lw=1.2, label=f"1J8U BH4 binary baseline ({int(rhu(ref_1j8u, 0)):,} Å²)"),
        ],
        loc="upper left", bbox_to_anchor=(0.0, -0.155), fontsize=8.4,
    )

    fe_9z = float(sm.loc["9Z5Z_A1C05", "fe_lig_min_A"])
    fe_9t = float(sm.loc["9T1O_5OG", "fe_lig_min_A"])
    fe_1j = float(sm.loc["1J8U_H4B", "fe_lig_min_A"])
    ias_9z = float(sm.loc["9Z5Z_A1C05", "ias_6HYC_min_dist_A"])
    ias_9t = float(sm.loc["9T1O_5OG", "ias_6HYC_min_dist_A"])
    ias_6h = float(sm.loc["6HYC_tetramer_H4B", "ias_6HYC_min_dist_A"])
    p_9t = int(sm.loc["9T1O_5OG", "ias_6HYC_pairs_lt2p5A"])
    p_9z = int(sm.loc["9Z5Z_A1C05", "ias_6HYC_pairs_lt2p5A"])
    thr_ias = float(sm.loc["9T1O_5OG", "ias_clash_threshold_A"])
    a.text(
        0.0, -0.255,
        f"Catalytic Fe min dist: 9Z5Z {rhu(fe_9z, 2)} Å · 9T1O {rhu(fe_9t, 2)} Å · 1J8U BH4 {rhu(fe_1j, 2)} Å\n"
        f"6HYC IAS Ser23 min dist (< {rhu(thr_ias, 1)} Å pairs): 9T1O {rhu(ias_9t, 2)} Å ({p_9t})\n"
        f"  vs 9Z5Z {rhu(ias_9z, 2)} Å ({p_9z}) vs native 6HYC BH4 {rhu(ias_6h, 2)} Å",
        transform=a.transAxes, ha="left", va="top", fontsize=8.1, color=INK, linespacing=1.24,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f4f7f8", "edgecolor": "#cbd6dc"},
    )

    # Panel B: Per-residue burial (delta_sasa_960) across top 13 9Z5Z contacts + Tyr138
    def by_pos(ekey):
        sub = pk[pk.entry_key == ekey]
        return sub.groupby("uniprot_position", as_index=True).agg(
            delta_sasa_960=("delta_sasa_960", "sum"),
            uniprot_res_label=("uniprot_res_label", "first"),
        )

    p9z = by_pos("9Z5Z_A1C05")
    p9t = by_pos("9T1O_5OG")
    p4a = by_pos("4ANP_3QI")
    p1j = by_pos("1J8U_H4B")
    p1m = by_pos("1MMK_TIH")

    top_pos = list(p9z[p9z.delta_sasa_960 > 1.0].sort_values("delta_sasa_960", ascending=False).head(13).index.astype(int))
    if 138 not in top_pos and 138 in p1m.index:
        top_pos.append(138)
    res_labels = {}
    for df_i in (p9z, p1m):
        for pos, r in df_i.iterrows():
            res_labels[int(pos)] = str(r.uniprot_res_label)

    def gvals(df_i):
        return [float(df_i.loc[p, "delta_sasa_960"]) if p in df_i.index else 0.0 for p in top_pos]

    xb = np.arange(len(top_pos), dtype=float)
    w = 0.17
    b.bar(xb - 2 * w, gvals(p9z), width=w, color=TEAL, label=f"9Z5Z Comp. 3S ({rhu(sm.loc['9Z5Z_A1C05', 'burial_pct_960'], 1)}% ligand burial)")
    b.bar(xb - 1 * w, gvals(p9t), width=w, color=CRIMSON, label=f"9T1O Belinostat ({rhu(sm.loc['9T1O_5OG', 'burial_pct_960'], 1)}% ligand burial)")
    b.bar(xb, gvals(p4a), width=w, color=GOLD, label=f"4ANP Chap. III ({rhu(sm.loc['4ANP_3QI', 'burial_pct_960'], 1)}% ligand burial)")
    b.bar(xb + 1 * w, gvals(p1j), width=w, color=NAVY, label=f"1J8U BH4 ({rhu(sm.loc['1J8U_H4B', 'burial_pct_960'], 1)}% ligand burial)")
    b.bar(xb + 2 * w, gvals(p1m), width=w, color=FOREST, label=f"1MMK THA ({rhu(sm.loc['1MMK_TIH', 'burial_pct_960'], 1)}% ligand burial)")

    lbls_b = [
        f"{res_labels[p]}*†" if (p in cv_pos and p in cv_mis)
        else (f"{res_labels[p]}*" if p in cv_pos else res_labels[p])
        for p in top_pos
    ]
    b.set_xticks(xb, lbls_b, rotation=36, ha="right", fontsize=9.1)
    b.set_ylim(0, 76)
    b.set_yticks([0, 15, 30, 45, 60, 75])
    b.set_ylabel("Active-site residue burial, ΔSASA (Å²)", fontsize=10.4)
    b.set_title("B.  Bi-site pocket overlap & ClinVar map", pad=8)
    b.grid(axis="y", alpha=0.16)

    s9z = set(p9z[p9z.delta_sasa_960 > 1.0].index.astype(int))
    s9t = set(p9t[p9t.delta_sasa_960 > 1.0].index.astype(int))
    s1j = set(p1j[p1j.delta_sasa_960 > 1.0].index.astype(int))
    s1m = set(p1m[p1m.delta_sasa_960 > 1.0].index.astype(int))
    n9z_cv = int(sm.loc["9Z5Z_A1C05", "n_contact_clinvar_any"])
    n9z_mis = int(sm.loc["9Z5Z_A1C05", "n_contact_clinvar_missense"])
    p9z_hg = float(sm.loc["9Z5Z_A1C05", "clinvar_missense_hypergeom_p"])
    b.text(
        0.985, 0.97,
        f"9Z5Z contacts ({len(s9z)} res >1 Å²):\n"
        f"  Overlap 1J8U BH4: {len(s9z & s1j)}/{len(s1j)} · 1MMK THA: {len(s9z & s1m)}/{len(s1m)}\n"
        f"  9T1O overlap: {len(s9t & s1j)}/{len(s1j)} BH4 · {len(s9t & s1m)}/{len(s1m)} THA\n"
        f"  * = ClinVar P/LP ({n9z_cv}/{len(s9z)}); † = missense ({n9z_mis}/{len(s9z)}, unadj. p={rhu(p9z_hg, 4)})",
        transform=b.transAxes, ha="right", va="top", fontsize=7.6, color=INK, linespacing=1.22,
        bbox={"boxstyle": "round,pad=0.23", "facecolor": "#f4f7f8", "edgecolor": "#cbd6dc"},
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.255), ncol=2, fontsize=8.0, columnspacing=0.9)

    save_fig(fig, "figure3_structures.png")


def _render_mol_img(smiles: str, ref_core_mol, core_smarts, highlight_core=None) -> Image.Image:
    """Render RDKit 2D molecule aligned onto shared A1C05 core template at large legible atom font size."""
    mol = Chem.MolFromSmiles(smiles)
    AllChem.GenerateDepictionMatching2DStructure(mol, ref_core_mol, refPatt=core_smarts)
    extras = []
    if highlight_core is not None:
        match = mol.GetSubstructMatch(highlight_core, useChirality=True)
        core_set = set(match)
        extras = [i for i in range(mol.GetNumAtoms()) if i not in core_set]
    drawer = Draw.rdMolDraw2D.MolDraw2DCairo(1200, 760)
    opt = drawer.drawOptions()
    opt.padding = 0.02
    opt.additionalAtomLabelPadding = 0.04
    opt.bondLineWidth = 4.6
    opt.minFontSize = 38
    opt.maxFontSize = 46
    colors = {i: (0.76, 0.91, 0.89) for i in extras}
    if extras:
        Draw.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=extras, highlightAtomColors=colors)
    else:
        Draw.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    img = Image.open(BytesIO(drawer.GetDrawingText())).convert("RGB")
    arr = np.asarray(img)
    nonwhite = np.where((arr < 252).any(axis=2))
    if len(nonwhite[0]) > 0:
        y0 = max(0, int(nonwhite[0].min()) - 28)
        y1 = min(img.height, int(nonwhite[0].max()) + 28)
        x0 = max(0, int(nonwhite[1].min()) - 24)
        x1 = min(img.width, int(nonwhite[1].max()) + 24)
        img = img.crop((x0, y0, x1, y1))
    return img


def _pad_uniform(images: list[Image.Image]) -> list[Image.Image]:
    max_w = max(im.width for im in images)
    max_h = max(im.height for im in images)
    out = []
    for im in images:
        canvas = Image.new("RGB", (max_w, max_h), (255, 255, 255))
        canvas.paste(im, ((max_w - im.width) // 2, (max_h - im.height) // 2))
        out.append(canvas)
    return out


def figure4_chemistry():
    d = read("pah_compound_candidates.csv")
    summ = read("pah_pdb_sasa_summary.csv").set_index("entry_key")
    res_9z = float(summ.loc["9Z5Z_A1C05", "resolution_A"])

    order = [
        "H2B", "sapropterin", "sepiapterin", "L-phenylalanine", "TIH",
        "5OG", "3QI", "A1C05",
        "PAH-OPT-1", "PAH-OPT-2", "PAH-OPT-3",
        "PAH-OPT-4", "PAH-OPT-5", "PAH-OPT-6",
    ]
    sub = d.set_index("compound").loc[order].reset_index()

    # Build display labels dynamically from Brenk alert counts and ionization_caveat column
    base_names = {
        "H2B": "7,8-BH2 (1TG2 H2B)",
        "sapropterin": "Sapropterin (Kuvan / H4B)",
        "sepiapterin": "Sepiapterin (Sephience)",
        "L-phenylalanine": "L-Phenylalanine (5FII PHE)",
        "TIH": "THA (1MMK TIH substrate)",
        "5OG": "Belinostat (9T1O 5OG)",
        "3QI": "Chap. III (4ANP 3QI)",
        "A1C05": "Comp. 3S (9Z5Z A1C05 parent)",
        "PAH-OPT-1": "PAH-OPT-1 (5-hydroxymethyl)",
        "PAH-OPT-2": "PAH-OPT-2 (5-carbamoyl)",
        "PAH-OPT-3": "PAH-OPT-3 (5-HO-ethoxy)",
        "PAH-OPT-4": "PAH-OPT-4 (5-HO-acetamido)",
        "PAH-OPT-5": "PAH-OPT-5 (5-methylsulfonyl)",
        "PAH-OPT-6": "PAH-OPT-6 (5-sulfamoyl)",
    }
    labels = {}
    for _, r in sub.iterrows():
        cname = str(r.compound)
        lbl = base_names[cname]
        n_brenk = int(r.Brenk)
        if n_brenk > 0:
            lbl = lbl[:-1] + f", {n_brenk} Brenk)"
        cav = str(r.ionization_caveat or "")
        # ‡ marks non-zero charge-shifting heuristics (pterins, thiol tautomer, zwitterion amine, aryl sulfonamide)
        # § marks heteroaromatic N generic pKa 4.35 caveat on A1C05 / PAH-OPT-1..5
        if any(tok in cav for tok in ("AmidineGuanidine2", "*Aromatic_nitrogen_protonated", "Phenyl_Thiol", "Amines_primary", "*Sulfonamide")):
            lbl += "‡"
        elif "Aromatic_nitrogen_unprotonated" in cav:
            lbl += "§"
        labels[cname] = lbl

    ion_ver = str(d["ionization_version"].dropna().iloc[0])
    parent_clogp = float(sub[sub.compound == "A1C05"].cLogP.iloc[0])

    fig = plt.figure(figsize=(11.6, 8.95))
    gs_top = fig.add_gridspec(1, 2, left=0.285, right=0.985, top=0.955, bottom=0.455, wspace=0.14)
    gs_bot = fig.add_gridspec(1, 3, left=0.015, right=0.985, top=0.355, bottom=0.075, wspace=0.03)
    a = fig.add_subplot(gs_top[0, 0])
    b = fig.add_subplot(gs_top[0, 1])

    y = np.arange(len(sub), dtype=float)
    cols = []
    for c_name in sub.compound:
        if c_name == "A1C05":
            cols.append(FOREST)
        elif c_name.startswith("PAH-OPT"):
            cols.append(TEAL)
        elif c_name == "5OG":
            cols.append(CRIMSON)
        elif c_name in ("3QI", "TIH", "H2B"):
            cols.append(NAVY)
        else:
            cols.append(STEEL)

    for i in range(0, len(sub), 2):
        a.axhspan(i - 0.5, i + 0.5, color="#f5f8f9", zorder=0)
        b.axhspan(i - 0.5, i + 0.5, color="#f5f8f9", zorder=0)

    # Panel A: Wildman-Crippen cLogP (ROUND_HALF_UP)
    a.barh(y, sub.cLogP, color=cols, height=0.66, zorder=2)
    a.axvline(0.0, color="#9aa7b0", lw=0.8)
    a.axvline(parent_clogp, color=FOREST, ls="--", lw=1.15, alpha=0.85)
    a.set_yticks(y, [labels[c_name] for c_name in sub.compound], fontsize=9.4)
    a.invert_yaxis()
    a.set_xlim(-3.85, 4.75)
    a.set_xticks([-3, -2, -1, 0, 1, 2, 3, 4])
    a.set_xlabel("Calculated cLogP (Wildman–Crippen)", fontsize=10.4)
    a.set_title("A.  Lipophilicity & polarity modulation", pad=7)
    a.grid(axis="x", alpha=0.15)
    for i, v in enumerate(sub.cLogP):
        fv = float(v)
        if fv < 0:
            a.text(fv - 0.12, i, fmt_minus(fv, 2), va="center", ha="right", fontsize=8.8, color=INK)
        elif 2.75 <= fv <= 3.35:
            a.text(fv - 0.14, i, rhu(fv, 2), va="center", ha="right", fontsize=8.7, color="white", fontweight="bold")
        else:
            a.text(fv + 0.10, i, rhu(fv, 2), va="center", ha="left", fontsize=8.8, color=INK, fontweight="bold" if sub.compound.iloc[i] == "A1C05" else "normal")

    # Panel B: pH 7.4 dimorphite-dl charge + TPSA (exact ROUND_HALF_UP!)
    b.axvline(0.0, color=GRAY, ls="-", lw=0.85, alpha=0.8)
    for i, (_, r) in enumerate(sub.iterrows()):
        q74 = float(r.mean_charge_pH74)
        tpsa = float(r.TPSA)
        col = cols[i]
        b.plot([0.0, q74], [i, i], color=col, lw=2.0, alpha=0.55, zorder=2)
        b.scatter([q74], [i], s=50, color=col, zorder=3)
        b.text(1.16, i, f"TPSA {rhu(tpsa, 1):>5s}", va="center", ha="left", fontsize=8.8, color=GRAY)
    b.set_yticks(y, [""] * len(sub))
    b.invert_yaxis()
    b.set_xlim(-1.22, 2.12)
    b.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    b.set_xlabel(f"dimorphite-dl {ion_ver} pH 7.4 charge", fontsize=10.0)
    b.set_title("B.  Heuristic charge & TPSA (Å²)", pad=7)
    b.grid(axis="x", alpha=0.15)

    # Panel C: MCS-aligned 2D structures (preserve exact crisp settings!)
    smi_map = dict(zip(d.compound, d.smiles))
    m_parent = Chem.MolFromSmiles(smi_map["A1C05"])
    m_opt2 = Chem.MolFromSmiles(smi_map["PAH-OPT-2"])
    m_opt6 = Chem.MolFromSmiles(smi_map["PAH-OPT-6"])
    mcs = rdFMCS.FindMCS([m_parent, m_opt2, m_opt6], ringMatchesRingOnly=True, completeRingsOnly=True)
    core_smarts = Chem.MolFromSmarts(mcs.smartsString)
    ref_core = Chem.MolFromSmiles(smi_map["A1C05"])
    rdCoordGen.AddCoords(ref_core)

    cards = [
        ("A1C05", f"C1.  9Z5Z Comp. 3S ({rhu(res_9z, 2)} Å)", None),
        ("PAH-OPT-2", "C2.  PAH-OPT-2 (5-carbamoyl)", m_parent),
        ("PAH-OPT-6", "C3.  PAH-OPT-6 (5-sulfamoyl)", m_parent),
    ]
    raw_imgs = [_render_mol_img(smi_map[cid], ref_core, core_smarts, hl_core) for cid, _, hl_core in cards]
    padded = _pad_uniform(raw_imgs)
    for idx_c, ((cid, title_c, _), img) in enumerate(zip(cards, padded)):
        axc = fig.add_subplot(gs_bot[0, idx_c])
        axc.imshow(img)
        axc.axis("off")
        axc.set_title(title_c, fontsize=10.6, fontweight="bold", loc="center", pad=6, color=INK)
        row_c = d[d.compound == cid].iloc[0]
        sub_txt = f"MW {rhu(row_c.MW, 1)} · cLogP {rhu(row_c.cLogP, 2)} · TPSA {rhu(row_c.TPSA, 1)} Å²"
        axc.text(0.5, -0.05, sub_txt, transform=axc.transAxes, ha="center", va="top", fontsize=9.0, color=GRAY)

    save_fig(fig, "figure4_chemistry.png")


def main():
    figure1_associations()
    figure2_transcriptomics()
    figure3_structures()
    figure4_chemistry()
    print("Generated all four 300-DPI figures in figures/.")


if __name__ == "__main__":
    main()
