"""Open Targets direct target-level genetics, UniProt-verified ClinVar alleles, and 2025-2026 human PKU/Phe/belinostat functional genomics audit (GSE294755, GSE291310, GSE307519)."""
import gzip
import io
import json
import re
import tarfile
from collections import defaultdict
from urllib.parse import quote

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu, pearsonr, spearmanr, t as student_t

from primary import ROOT, eutil, fetch, uniprot_sequence

PANEL = [
    ("PAH", "ENSG00000171759", "P00439", "Core Phe hydroxylase"),
    ("GCH1", "ENSG00000131979", "P30793", "BH4 de novo synthesis"),
    ("PTS", "ENSG00000150787", "Q03393", "BH4 de novo synthesis"),
    ("SPR", "ENSG00000116096", "P35270", "BH4 de novo synthesis"),
    ("QDPR", "ENSG00000151552", "P09417", "BH4 recycling"),
    ("PCBD1", "ENSG00000166228", "P61457", "BH4 recycling"),
    ("DNAJC12", "ENSG00000108176", "Q9UKB3", "PAH/TH/TPH co-chaperone"),
    ("TH", "ENSG00000180176", "P07101", "Aromatic amino acid hydroxylase"),
    ("TPH1", "ENSG00000129167", "P17752", "Aromatic amino acid hydroxylase"),
    ("TPH2", "ENSG00000139287", "Q8IWU9", "Aromatic amino acid hydroxylase"),
    ("SLC7A5", "ENSG00000103257", "Q01650", "LAT1 neutral AA transport"),
    ("SLC3A2", "ENSG00000168003", "P08195", "LAT1 heavy chain (4F2hc)"),
    ("SLC16A10", "ENSG00000112394", "Q8TF71", "TAT1 aromatic AA transport"),
    ("SLC6A19", "ENSG00000174358", "Q695T7", "B0AT1 renal/gut AA transport"),
    ("HPD", "ENSG00000158104", "P32754", "Tyrosine catabolism"),
    ("TAT", "ENSG00000198650", "P17735", "Tyrosine catabolism"),
    ("HSPA1A", "ENSG00000204389", "P0DMV8", "Proteostasis / HSP70"),
    ("HSPA5", "ENSG00000044574", "P11021", "ER chaperone / UPR"),
    ("HSP90AA1", "ENSG00000080824", "P07900", "Proteostasis / HSP90"),
    ("STUB1", "ENSG00000103266", "Q9UNE7", "CHIP E3 ubiquitin ligase"),
    ("HDAC6", "ENSG00000094631", "Q9UBN7", "Cytosolic deacetylase"),
    ("HDAC1", "ENSG00000116478", "Q13547", "Nuclear class I HDAC"),
    ("BDNF", "ENSG00000176697", "P23560", "Neurotrophic signaling"),
    ("DDC", "ENSG00000132437", "P20711", "Monoamine decarboxylase"),
]
PANEL_GENES = [g for g, _, _, _ in PANEL]
PANEL_SET = set(PANEL_GENES)

# Pathway benchmark genes reported separately from the pre-nominated 24-gene panel:
# KEGG proteasome subunits + FOXO/mTOR/ATF4 stress & HDACi targets (PMID 41387948, 41308641, 42587037)
PROTEASOME_GENES = [
    "PSMA1", "PSMA2", "PSMA3", "PSMA4", "PSMA5", "PSMA6", "PSMA7",
    "PSMB1", "PSMB2", "PSMB3", "PSMB4", "PSMB5", "PSMB6", "PSMB7",
    "PSMC1", "PSMC2", "PSMC3", "PSMC4", "PSMC5", "PSMC6",
    "PSMD1", "PSMD2", "PSMD3", "PSMD4", "PSMD6", "PSMD7", "PSMD8",
    "PSMD11", "PSMD12", "PSMD13", "PSMD14",
]
EXTRA_BENCHMARK = set(PROTEASOME_GENES) | {
    "FOXO1", "FOXO3", "MTOR", "RPTOR", "ATF4", "DDIT3", "CDKN1A", "IL4I1",
    "IL4", "IL5", "IL13", "GATA3", "STAT6", "MYC", "SQSTM1", "TFEB",
    "HDAC2", "HDAC3", "SLC7A11", "ASNS", "PHGDH", "PSAT1",
    "PIK3R6", "SAFB2", "UBXN8", "CRELD2",
    "COL6A2", "COL6A1", "APOE", "MGLL", "CDR2", "LMNA", "JUN", "OSBPL9",
}

DISEASES = [
    ("MONDO_0009861", "phenylketonuria"),
    ("MONDO_0016543", "hyperphenylalaninemia due to tetrahydrobiopterin deficiency"),
    ("MONDO_0005180", "Parkinson disease"),
]

AA3 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
    "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
    "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "*",
}
P_RE = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)((?:[A-Z][a-z]{2}|Ter|\*|fs|del|dup|ins)[^)]*)\)")


def classify_consequence(ref3: str, alt_full: str) -> str:
    if "fs" in alt_full or "Ter" in alt_full or "*" in alt_full:
        return "truncating"
    if re.fullmatch(r"[A-Z][a-z]{2}", alt_full) and alt_full != ref3:
        return "missense"
    if any(tok in alt_full for tok in ("del", "dup", "ins", "ext")):
        return "inframe_indel"
    return "other"


def pah_domain(pos: int) -> str:
    if pos <= 33:
        return "ACT/IAS regulatory (1-33)"
    if pos <= 117:
        return "ACT regulatory core (34-117)"
    if pos <= 410:
        return "Catalytic domain (118-410)"
    return "Oligomerization domain (411-452)"


def pah_macro_domain(pos: int) -> str:
    if pos <= 117:
        return "ACT regulatory (1-117)"
    if pos <= 410:
        return "Catalytic (118-410)"
    return "Oligomerization (411-452)"


def query_open_targets():
    """Query Open Targets direct target-disease scores (enableIndirect: false) directly by panel Ensembl IDs (zero pagination loss)."""
    q_ver = "query { meta { apiVersion { x y z } dataVersion { year month } } }"
    ver_obj = json.loads(fetch("https://api.platform.opentargets.org/api/v4/graphql", "ot/meta.json", post={"query": q_ver}).read_text())
    dv = ver_obj["data"]["meta"]["dataVersion"]
    release = f"{dv['year']}.{int(dv['month']):02d}"

    q_dis = """
    query($efoId: String!) {
      disease(efoId: $efoId) {
        id name
        associatedTargets(enableIndirect: false, page: {index: 0, size: 1}) { count }
      }
    }
    """
    dis_meta = {}
    for efo_id, fallback_name in DISEASES:
        d_obj = json.loads(fetch(
            "https://api.platform.opentargets.org/api/v4/graphql",
            f"ot/{efo_id}_meta.json",
            post={"query": q_dis, "variables": {"efoId": efo_id}},
        ).read_text())["data"]["disease"]
        dis_meta[efo_id] = (d_obj["name"] or fallback_name, int(d_obj["associatedTargets"]["count"]))

    q_targets = """
    query($ids: [String!]!) {
      targets(ensemblIds: $ids) {
        id approvedSymbol
        tractability { label modality value }
        MONDO_0009861: associatedDiseases(enableIndirect: false, BFilter: "MONDO_0009861", page: {index: 0, size: 20}) {
          count rows { disease { id name } score datatypeScores { id score } }
        }
        MONDO_0016543: associatedDiseases(enableIndirect: false, BFilter: "MONDO_0016543", page: {index: 0, size: 20}) {
          count rows { disease { id name } score datatypeScores { id score } }
        }
        MONDO_0005180: associatedDiseases(enableIndirect: false, BFilter: "MONDO_0005180", page: {index: 0, size: 20}) {
          count rows { disease { id name } score datatypeScores { id score } }
        }
      }
    }
    """
    t_payload = json.loads(fetch(
        "https://api.platform.opentargets.org/api/v4/graphql",
        "ot/panel_targets_direct_v2.json",
        post={"query": q_targets, "variables": {"ids": [ens for _, ens, _, _ in PANEL]}},
    ).read_text())
    t_by_ens = {t["id"]: t for t in t_payload["data"]["targets"]}

    rows = []
    for efo_id, _ in DISEASES:
        dis_name, total_direct = dis_meta[efo_id]
        for sym, ens, uni, cat in PANEL:
            t_rec = t_by_ens.get(ens, {})
            tract = t_rec.get("tractability") or []
            tr_sm = "; ".join(x["label"] for x in tract if x.get("modality") == "SM" and x.get("value"))
            tr_ab = "; ".join(x["label"] for x in tract if x.get("modality") == "AB" and x.get("value"))
            tr_pr = "; ".join(x["label"] for x in tract if x.get("modality") == "PR" and x.get("value"))
            hits = [r for r in (t_rec.get(efo_id, {}).get("rows") or []) if r["disease"]["id"] == efo_id]
            has_row = len(hits) > 0
            if has_row:
                score = float(hits[0]["score"])
                dt_map = {x["id"]: float(x["score"]) for x in hits[0].get("datatypeScores", [])}
            else:
                score, dt_map = 0.0, {}
            rows.append({
                "record": "association",
                "gene": sym,
                "ensembl_id": ens,
                "uniprot": uni,
                "pathway_group": cat,
                "disease_id": efo_id,
                "disease_name": dis_name,
                "ot_release": release,
                "has_direct_row": has_row,
                "score": score,
                "genetic_association": dt_map.get("genetic_association", 0.0),
                "known_drug": dt_map.get("known_drug", 0.0),
                "literature": dt_map.get("literature", 0.0),
                "animal_model": dt_map.get("animal_model", 0.0),
                "total_disease_direct_targets": total_direct,
                "tractability_sm": tr_sm,
                "tractability_ab": tr_ab,
                "tractability_pr": tr_pr,
            })
    n_present = sum(1 for r in rows if r["has_direct_row"])
    pah_pku = next(r for r in rows if r["gene"] == "PAH" and r["disease_id"] == "MONDO_0009861")
    print(
        f"Open Targets {release}: queried {len(PANEL)} Ensembl IDs x {len(DISEASES)} diseases ({n_present}/{len(rows)} direct rows, zero pagination loss). "
        f"PAH-PKU overall={pah_pku['score']:.3f}, genetic_association={pah_pku['genetic_association']:.3f}, SM=[{pah_pku['tractability_sm']}]."
    )
    return rows


def _is_strict_pathogenic(desc: str) -> bool:
    low = desc.strip().lower()
    if not low:
        return False
    if any(bad in low for bad in ("conflict", "uncertain", "benign")):
        return False
    head = low.split(";")[0].split(",")[0].strip()
    return head in {
        "pathogenic",
        "likely pathogenic",
        "pathogenic/likely pathogenic",
        "pathogenic/pathogenic",
    }


def _fetch_clinvar_esummary(sym: str, chunk: list[str], tag: str) -> dict:
    """Fetch ClinVar esummary with adaptive bisection if NCBI's 10 MB XML-to-JSON limit is exceeded; assert 'result' is always present."""
    es_path = eutil("esummary", f"clinvar/{sym}_sum50_{tag}.json", db="clinvar", id=",".join(chunk), retmode="json")
    payload = json.loads(es_path.read_text())
    if "result" in payload and isinstance(payload["result"], dict):
        return payload["result"]
    es_path.unlink(missing_ok=True)
    if len(chunk) <= 1:
        raise RuntimeError(f"ClinVar esummary missing 'result' for {sym} single ID {chunk}: {payload}")
    mid = len(chunk) // 2
    left = _fetch_clinvar_esummary(sym, chunk[:mid], f"{tag}a")
    right = _fetch_clinvar_esummary(sym, chunk[mid:], f"{tag}b")
    merged = {}
    merged.update(left)
    merged.update(right)
    return merged


def query_clinvar_verified():
    """Paginated ClinVar search (retmax=500, esummary chunk<=50 with adaptive bisection) for strict Pathogenic/Likely pathogenic germline alleles verified against UniProt."""
    rows = []
    pah_excl = defaultdict(int)
    pah_raw_total = 0

    for sym, ens, uni, cat in PANEL:
        seq = uniprot_sequence(uni)
        term = f'{sym}[gene] AND ("clinsig pathogenic"[Properties] OR "clinsig likely pathogenic"[Properties])'
        all_ids = []
        retstart = 0
        total_hits = None
        while True:
            sr = json.loads(eutil(
                "esearch", f"clinvar/{sym}_s{retstart}.json",
                db="clinvar", term=term, retmode="json", retmax=500, retstart=retstart,
            ).read_text())["esearchresult"]
            if total_hits is None:
                total_hits = int(sr["count"])
            ids = sr["idlist"]
            if not ids:
                break
            all_ids.extend(ids)
            retstart += len(ids)
            if retstart >= total_hits:
                break

        if sym == "PAH":
            pah_raw_total = len(all_ids)

        verified = []
        chunk_size = 50
        for chunk_i in range(0, len(all_ids), chunk_size):
            chunk = all_ids[chunk_i : chunk_i + chunk_size]
            if not chunk:
                continue
            res = _fetch_clinvar_esummary(sym, chunk, str(chunk_i))
            for cid in chunk:
                rec = res.get(str(cid))
                if not isinstance(rec, dict):
                    if sym == "PAH":
                        pah_excl["missing_record"] += 1
                    continue
                gc = rec.get("germline_classification") or {}
                desc = (gc.get("description") or "").strip()
                if not _is_strict_pathogenic(desc):
                    if sym == "PAH":
                        pah_excl["non_strict_clinsig"] += 1
                    continue
                rec_genes = {g.get("symbol") for g in rec.get("genes") or [] if isinstance(g, dict)}
                title = rec.get("title") or ""
                if f"({sym}):" not in title or sym not in rec_genes:
                    if sym == "PAH":
                        pah_excl["multi_gene_cnv_or_non_canonical"] += 1
                    continue
                m = P_RE.search(title)
                if not m:
                    if sym == "PAH":
                        if re.search(r"c\.\d+[+-]\d+", title) or "IVS" in title:
                            pah_excl["splice_or_intronic"] += 1
                        elif re.search(r"\(p\.[A-Z][a-z]{2}\d+=\)", title):
                            pah_excl["synonymous_protein_hgvs"] += 1
                        elif "(p." in title:
                            pah_excl["complex_protein_format"] += 1
                        else:
                            pah_excl["coding_without_protein_hgvs"] += 1
                    continue
                ref3, pos_s, alt_full = m.group(1), m.group(2), m.group(3)
                pos = int(pos_s)
                ref1 = AA3.get(ref3)
                if ref3 == "Ter" and pos == len(seq) + 1 and "ext" in alt_full:
                    if sym == "PAH":
                        pah_excl["stop_loss_extension"] += 1
                    continue
                if not ref1 or pos < 1 or pos > len(seq) or seq[pos - 1] != ref1:
                    if sym == "PAH":
                        pah_excl["uniprot_residue_mismatch"] += 1
                    continue
                cclass = classify_consequence(ref3, alt_full)
                row = {
                    "record": "clinvar_variant",
                    "gene": sym,
                    "ensembl_id": ens,
                    "uniprot": uni,
                    "pathway_group": cat,
                    "clinvar_uid": str(cid),
                    "accession": rec.get("accession") or "",
                    "title": title,
                    "clinical_significance": desc,
                    "review_status": (gc.get("review_status") or "").strip(),
                    "uniprot_position": pos,
                    "uniprot_ref": ref1,
                    "uniprot_change": f"p.{ref3}{pos}{alt_full}",
                    "consequence_class": cclass,
                    "pah_domain": pah_domain(pos) if sym == "PAH" else "",
                    "pah_macro_domain": pah_macro_domain(pos) if sym == "PAH" else "",
                    "raw_clinvar_hits": total_hits,
                }
                verified.append(row)
        rows.extend(verified)
        n_mis = sum(1 for r in verified if r["consequence_class"] == "missense")
        n_tr = sum(1 for r in verified if r["consequence_class"] == "truncating")
        n_if = sum(1 for r in verified if r["consequence_class"] == "inframe_indel")
        n_uniq_p = len({r["uniprot_change"] for r in verified})
        print(f"  ClinVar {sym:9s}: {len(verified):4d} / {total_hits:4d} strict UniProt-verified alleles ({n_uniq_p} unique protein changes; mis={n_mis}, trunc={n_tr}, indel={n_if})")

    # Store PAH exclusion audit and residue-level baseline metadata cleanly in pah_genetic_variants.csv
    pah_v = [r for r in rows if r.get("record") == "clinvar_variant" and r.get("gene") == "PAH"]
    pah_uniq_changes = len({r["uniprot_change"] for r in pah_v})
    pah_any_pos = len({r["uniprot_position"] for r in pah_v})
    pah_mis_pos = len({r["uniprot_position"] for r in pah_v if r["consequence_class"] == "missense"})
    for reason, cnt in sorted(pah_excl.items()):
        rows.append({
            "record": "clinvar_exclusion_audit",
            "gene": "PAH",
            "ensembl_id": "ENSG00000171759",
            "uniprot": "P00439",
            "pathway_group": reason,
            "raw_clinvar_hits": pah_raw_total,
            "uniprot_position": cnt,
        })
    for metric, val in [
        ("unique_protein_changes", pah_uniq_changes),
        ("baseline_protein_length_aa", len(uniprot_sequence("P00439"))),
        ("baseline_any_clinvar_residues", pah_any_pos),
        ("baseline_missense_clinvar_residues", pah_mis_pos),
    ]:
        rows.append({
            "record": "clinvar_residue_baseline",
            "gene": "PAH",
            "ensembl_id": "ENSG00000171759",
            "uniprot": "P00439",
            "pathway_group": metric,
            "raw_clinvar_hits": pah_raw_total,
            "uniprot_position": val,
        })
    print(f"  PAH ClinVar exclusion breakdown (raw={pah_raw_total}, verified={len(pah_v)}, unique_changes={pah_uniq_changes}): {dict(pah_excl)}")
    print(f"  PAH residue-level baseline (452 aa): any-ClinVar={pah_any_pos}/452 ({100*pah_any_pos/452:.1f}%), missense={pah_mis_pos}/452 ({100*pah_mis_pos/452:.1f}%)")
    return rows


def deseq2_size_factors(counts: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Exact upstream DESeq2 median-of-ratios size factors (NO GM=1 rescaling)."""
    pos_mask = (counts > 0).all(axis=1)
    n_pos = int(pos_mask.sum())
    if n_pos < 50:
        raise ValueError(f"Too few strictly positive genes for DESeq2 median-of-ratios: {n_pos}")
    sub = counts[pos_mask].astype(float)
    log_ref = np.mean(np.log(sub), axis=1, keepdims=True)
    sf = np.exp(np.median(np.log(sub) - log_ref, axis=0))
    gm = float(np.exp(np.mean(np.log(sf))))
    return sf, n_pos, gm


def quantile_normalize(mat: np.ndarray) -> np.ndarray:
    """Standard Bolstad quantile normalization across columns."""
    order = np.argsort(mat, axis=0)
    sorted_mat = np.sort(mat, axis=0)
    row_means = np.mean(sorted_mat, axis=1)
    out = np.empty_like(mat, dtype=float)
    for j in range(mat.shape[1]):
        out[order[:, j], j] = row_means
    return out


def welch_contrast(genes, X_a, X_b, raw_a=None, raw_b=None, paired=False):
    """Vectorized two-sided Welch t-test + 95% CI + exact Mann-Whitney U + BH-FDR (full & 24-gene panel)."""
    na, nb = X_a.shape[1], X_b.shape[1]
    ma = np.mean(X_a, axis=1)
    mb = np.mean(X_b, axis=1)
    diff = ma - mb
    va = np.var(X_a, axis=1, ddof=1)
    vb = np.var(X_b, axis=1, ddof=1)
    se2 = va / na + vb / nb
    valid = np.isfinite(diff) & np.isfinite(se2) & (se2 > 0)

    n = len(genes)
    pvals = np.full(n, np.nan)
    ci_lo = np.full(n, np.nan)
    ci_hi = np.full(n, np.nan)
    tstat = np.full(n, np.nan)
    mw_p = np.full(n, np.nan)

    idx = np.where(valid)[0]
    se = np.sqrt(se2[idx])
    num = (va[idx] / na + vb[idx] / nb) ** 2
    den = (va[idx] / na) ** 2 / (na - 1) + (vb[idx] / nb) ** 2 / (nb - 1)
    df = num / np.where(den > 0, den, np.nan)
    t_v = diff[idx] / se
    p_v = 2.0 * student_t.sf(np.abs(t_v), df)
    crit = student_t.ppf(0.975, df)
    tstat[idx] = t_v
    pvals[idx] = p_v
    ci_lo[idx] = diff[idx] - crit * se
    ci_hi[idx] = diff[idx] + crit * se

    # Exact Mann-Whitney U on valid rows
    for i in idx:
        try:
            mw_p[i] = float(mannwhitneyu(X_a[i], X_b[i], alternative="two-sided", method="exact").pvalue)
        except Exception:
            mw_p[i] = float(mannwhitneyu(X_a[i], X_b[i], alternative="two-sided").pvalue)

    qvals = np.full(n, np.nan)
    if len(idx) > 0:
        qvals[idx] = false_discovery_control(pvals[idx])

    panel_mask = np.array([g in PANEL_SET for g in genes])
    p_idx = np.where(valid & panel_mask)[0]
    q_panel = np.full(n, np.nan)
    if len(p_idx) > 0:
        q_panel[p_idx] = false_discovery_control(pvals[p_idx])

    raw_rho = np.nan
    if raw_a is not None and raw_b is not None and len(idx) > 10:
        rdiff = np.mean(raw_a, axis=1) - np.mean(raw_b, axis=1)
        ok = valid & np.isfinite(rdiff)
        raw_rho = float(spearmanr(diff[ok], rdiff[ok]).statistic)

    paired_p = np.full(n, np.nan)
    paired_q = np.full(n, np.nan)
    paired_q_panel = np.full(n, np.nan)
    paired_ci_lo = np.full(n, np.nan)
    paired_ci_hi = np.full(n, np.nan)
    if paired and na == nb and na >= 3:
        dmat = X_a - X_b
        dm = np.mean(dmat, axis=1)
        ds = np.std(dmat, axis=1, ddof=1)
        pvalid = np.isfinite(dm) & np.isfinite(ds) & (ds > 0)
        pidx = np.where(pvalid)[0]
        pse = ds[pidx] / np.sqrt(na)
        pt = dm[pidx] / pse
        pcrit = student_t.ppf(0.975, na - 1)
        paired_p[pidx] = 2.0 * student_t.sf(np.abs(pt), na - 1)
        paired_ci_lo[pidx] = dm[pidx] - pcrit * pse
        paired_ci_hi[pidx] = dm[pidx] + pcrit * pse
        if len(pidx) > 0:
            paired_q[pidx] = false_discovery_control(paired_p[pidx])
        ppidx = np.where(pvalid & panel_mask)[0]
        if len(ppidx) > 0:
            paired_q_panel[ppidx] = false_discovery_control(paired_p[ppidx])

    df_out = pd.DataFrame({
        "gene_symbol": genes,
        "mean_a": ma,
        "mean_b": mb,
        "log2fc": diff,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "t_stat": tstat,
        "welch_p": pvals,
        "bh_q": qvals,
        "q_panel": q_panel,
        "mw_p": mw_p,
        "paired_ci_lo": paired_ci_lo,
        "paired_ci_hi": paired_ci_hi,
        "paired_p": paired_p,
        "paired_q": paired_q,
        "paired_q_panel": paired_q_panel,
    })
    return df_out, int(len(idx)), int(len(p_idx)), raw_rho


def proteasome_permutation_stats(df_c: pd.DataFrame, n_perm: int = 10000, seed: int = 20261207):
    """Empirical fixed-seed permutation test comparing observed 31-core-subunit proteasome median log2FC against random draws without replacement."""
    prot = df_c[df_c["gene_symbol"].isin(PROTEASOME_GENES)].dropna(subset=["log2fc"])
    n_tested = len(prot)
    if n_tested == 0:
        return 0, 0, np.nan, np.nan, np.nan
    n_down = int((prot["log2fc"] < 0).sum())
    obs_med = float(prot["log2fc"].median())
    pool = df_c["log2fc"].dropna().to_numpy(dtype=float)
    n_pool = len(pool)
    if n_pool < n_tested:
        return n_tested, n_down, obs_med, np.nan, np.nan
    rng = np.random.default_rng(seed)
    perm_meds = np.empty(n_perm, dtype=float)
    for k in range(n_perm):
        perm_meds[k] = np.median(pool[rng.choice(n_pool, size=n_tested, replace=False)])
    p_two = float((np.sum(np.abs(perm_meds) >= abs(obs_med)) + 1) / (n_perm + 1))
    p_one = float((np.sum(perm_meds <= obs_med) + 1) / (n_perm + 1))
    return n_tested, n_down, obs_med, p_two, p_one


def mean_within_group_corr(X: np.ndarray, groups: list[str]) -> float:
    corrs = []
    for grp in sorted(set(groups)):
        idx = [i for i, g in enumerate(groups) if g == grp]
        for a_i in range(len(idx)):
            for b_i in range(a_i + 1, len(idx)):
                x, y = X[:, idx[a_i]], X[:, idx[b_i]]
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() > 10:
                    corrs.append(float(pearsonr(x[ok], y[ok]).statistic))
    return float(np.mean(corrs)) if corrs else np.nan


def audit_gse294755():
    """Audit GSE294755 human PKU patient-derived iPSCs (Agilent GPL21185, N=19, rs113883650 Carrier vs Noncarrier x High vs Low Phe) + raw Agilent sensitivity check."""
    gpl_path = fetch(
        "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL21185&targ=self&form=text&view=data",
        "geo/GPL21185_table.txt",
    )
    gpl_map = {}
    with gpl_path.open("r", errors="replace") as fh:
        in_tbl = False
        idx_id = idx_ct = idx_sym = -1
        for line in fh:
            if line.startswith("!platform_table_begin"):
                in_tbl = True
                hdr = next(fh).strip().split("\t")
                idx_id, idx_ct, idx_sym = hdr.index("ID"), hdr.index("CONTROL_TYPE"), hdr.index("GENE_SYMBOL")
                continue
            if line.startswith("!platform_table_end"):
                break
            if in_tbl:
                parts = line.rstrip("\n").split("\t")
                if len(parts) > idx_sym and parts[idx_ct] == "FALSE" and parts[idx_sym].strip():
                    gpl_map[parts[idx_id].strip()] = parts[idx_sym].strip()

    sm_path = fetch(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE294nnn/GSE294755/matrix/GSE294755_series_matrix.txt.gz",
        "geo/GSE294755_series_matrix.txt.gz",
    )
    with gzip.open(sm_path, "rt", errors="replace") as fh:
        lines = fh.readlines()
    titles = [x.strip('"') for x in next(l for l in lines if l.startswith("!Sample_title")).strip().split("\t")[1:]]
    gsms = [x.strip('"') for x in next(l for l in lines if l.startswith("!Sample_geo_accession")).strip().split("\t")[1:]]
    beg = next(i for i, l in enumerate(lines) if l.startswith("!series_matrix_table_begin")) + 1
    end = next(i for i, l in enumerate(lines) if l.startswith("!series_matrix_table_end"))
    mat = pd.read_csv(io.StringIO("".join(lines[beg:end])), sep="\t")
    mat["gene_symbol"] = mat["ID_REF"].map(gpl_map)
    mat = mat.dropna(subset=["gene_symbol"])
    # Collapse duplicate probes per HGNC gene by arithmetic mean (log2 scale)
    gene_df = mat.groupby("gene_symbol", sort=True)[gsms].mean()
    genes = gene_df.index.tolist()
    X_dep = gene_df.to_numpy(dtype=float)

    # Sensitivity check: parse raw Agilent Feature Extraction gProcessedSignal from GSE294755_RAW.tar
    raw_tar = fetch(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE294nnn/GSE294755/suppl/GSE294755_RAW.tar",
        "geo/GSE294755_RAW.tar",
    )
    raw_cols = {}
    pik3r6_bg_flags = {}
    with tarfile.open(raw_tar) as tf:
        for member in tf.getmembers():
            m = re.match(r"(GSM\d+)_", member.name)
            if not m:
                continue
            gsm = m.group(1)
            fobj = tf.extractfile(member)
            with gzip.open(fobj, "rt", errors="replace") as gz:
                p_idx = s_idx = c_idx = bg_idx = -1
                vals = defaultdict(list)
                for line in gz:
                    if line.startswith("FEATURES\t"):
                        hdr = line.strip().split("\t")
                        p_idx = hdr.index("ProbeName")
                        s_idx = hdr.index("gProcessedSignal")
                        c_idx = hdr.index("ControlType")
                        bg_idx = hdr.index("gIsWellAboveBG") if "gIsWellAboveBG" in hdr else -1
                    elif line.startswith("DATA\t") and p_idx >= 0:
                        parts = line.rstrip("\n").split("\t")
                        if parts[c_idx] == "0":
                            sym = gpl_map.get(parts[p_idx])
                            if sym:
                                if sym == "PIK3R6" and bg_idx >= 0:
                                    pik3r6_bg_flags[gsm] = int(parts[bg_idx])
                                try:
                                    v = float(parts[s_idx])
                                    if v > 0:
                                        vals[sym].append(np.log2(v))
                                except ValueError:
                                    pass
                raw_cols[gsm] = {k: float(np.mean(v)) for k, v in vals.items()}
    raw_df = pd.DataFrame({g: pd.Series(raw_cols[g]) for g in gsms}).reindex(genes)
    # Quantile-normalize raw log2(gProcessedSignal) across the 19 arrays for sensitivity comparison
    raw_fill = raw_df.fillna(raw_df.median(axis=0)).to_numpy(dtype=float)
    X_raw_qn = quantile_normalize(raw_fill)

    # Donor-line-aware metadata parsing (10 PKU patient iPSC donor lines: 5 Carrier, 5 Noncarrier; Noncarrier_5 lacks HighPhe array)
    groups = []
    sample_rows = []
    col_map = {}
    for j, (gsm, title) in enumerate(zip(gsms, titles)):
        carrier = "Carrier" if title.startswith("Carrier") else "Noncarrier"
        phe = "HighPhe" if "high Phe" in title else "LowPhe"
        line_num = int(title.split()[-1])
        line_id = f"{carrier}_{line_num}"
        grp = f"{carrier}_{phe}"
        groups.append(grp)
        col_map[(carrier, line_num, phe)] = j
        sample_rows.append({
            "cohort": "GSE294755",
            "sample_id": gsm,
            "sample_title": title,
            "tissue_model": "PKU patient iPSC (Agilent GPL21185)",
            "group": grp,
            "genotype_stratum": carrier,
            "treatment_arm": "600uM_HighPhe" if phe == "HighPhe" else "215uM_LowPhe",
            "donor_or_rep": line_id,
            "library_size_or_median": float(np.nanmedian(X_dep[:, j])),
            "deseq2_size_factor": np.nan,
            "raw_median_log2_signal": float(np.nanmedian(raw_fill[:, j])),
        })

    def _build_line_mats(M):
        car_avg = np.column_stack([
            0.5 * (M[:, col_map[("Carrier", k, "LowPhe")]] + M[:, col_map[("Carrier", k, "HighPhe")]])
            for k in range(1, 6)
        ])
        non_avg = np.column_stack([
            0.5 * (M[:, col_map[("Noncarrier", k, "LowPhe")]] + M[:, col_map[("Noncarrier", k, "HighPhe")]])
            if k <= 4 else M[:, col_map[("Noncarrier", 5, "LowPhe")]]
            for k in range(1, 6)
        ])
        c_lo = np.column_stack([M[:, col_map[("Carrier", k, "LowPhe")]] for k in range(1, 6)])
        n_lo = np.column_stack([M[:, col_map[("Noncarrier", k, "LowPhe")]] for k in range(1, 6)])
        c_hi = np.column_stack([M[:, col_map[("Carrier", k, "HighPhe")]] for k in range(1, 6)])
        n_hi = np.column_stack([M[:, col_map[("Noncarrier", k, "HighPhe")]] for k in range(1, 5)])
        p_hi = np.column_stack([c_hi, n_hi])
        p_lo = np.column_stack([c_lo, n_lo[:, :4]])
        d_car = c_hi - c_lo
        d_non = n_hi - n_lo[:, :4]
        return {
            "line_avg": (car_avg, non_avg),
            "low_phe": (c_lo, n_lo),
            "high_phe": (c_hi, n_hi),
            "paired_phe": (p_hi, p_lo),
            "paired_int": (d_car, d_non),
        }

    dep_m = _build_line_mats(X_dep)
    raw_m = _build_line_mats(X_raw_qn)
    rep_r = mean_within_group_corr(X_dep, groups)
    raw_rep_r = mean_within_group_corr(X_raw_qn, groups)

    # Report within-line Low-vs-High Pearson r across the 9 paired donor lines
    within_line_r = [
        float(pearsonr(X_dep[:, col_map[(c, k, "LowPhe")]], X_dep[:, col_map[(c, k, "HighPhe")]]).statistic)
        for c, max_k in [("Carrier", 5), ("Noncarrier", 4)]
        for k in range(1, max_k + 1)
    ]
    print(f"  GSE294755 within-line Low/High correlation (9 paired lines): r={min(within_line_r):.3f}-{max(within_line_r):.3f} (mean {np.mean(within_line_r):.3f}); PIK3R6 wellAboveBG={sum(pik3r6_bg_flags.values())}/{len(pik3r6_bg_flags)}")

    contrasts_spec = [
        (
            "GSE294755_Carrier_vs_Noncarrier_LineAvg",
            "Donor-line-averaged rs113883650 Carrier (5 lines) vs Noncarrier (5 lines)",
            "line_avg", False, False,
        ),
        (
            "GSE294755_Carrier_vs_Noncarrier_LowPhe",
            "rs113883650 Carrier (5 lines) vs Noncarrier (5 lines) at Low Phe (215 uM)",
            "low_phe", False, False,
        ),
        (
            "GSE294755_Carrier_vs_Noncarrier_HighPhe",
            "rs113883650 Carrier (5 lines) vs Noncarrier (4 lines) at High Phe (600 uM)",
            "high_phe", False, False,
        ),
        (
            "GSE294755_Paired_HighPhe_vs_LowPhe",
            "Paired High Phe (600 uM) vs Low Phe (215 uM) across 9 paired donor lines",
            "paired_phe", True, True,
        ),
        (
            "GSE294755_Paired_Carrier_x_Phe_Interaction",
            "Paired Carrier x Phe interaction: per-line Delta(600 - 215 uM) Carrier (5) vs Noncarrier (4)",
            "paired_int", False, True,
        ),
    ]
    c_meta, res_frames = [], []
    for cid, desc, key, run_paired_onesample, is_paired_design in contrasts_spec:
        xa, xb = dep_m[key]
        ra, rb = raw_m[key]
        df_c, m, mp, rho_raw = welch_contrast(genes, xa, xb, ra, rb, paired=run_paired_onesample)
        df_c.insert(0, "contrast_id", cid)
        res_frames.append(df_c)
        n_pt, n_pd, p_med, perm_p2, perm_p1 = proteasome_permutation_stats(df_c)
        n_wq05 = int((df_c["bh_q"] < 0.05).sum())
        n_wp05 = int((df_c["welch_p"] < 0.05).sum())
        n_pq05 = int((df_c["paired_q"] < 0.05).sum()) if run_paired_onesample else (n_wq05 if is_paired_design else 0)
        n_pp05 = int((df_c["paired_p"] < 0.05).sum()) if run_paired_onesample else (n_wp05 if is_paired_design else 0)
        min_q = float(df_c["bh_q"].min()) if df_c["bh_q"].notna().any() else np.nan
        min_pq = float(df_c["paired_q"].min()) if run_paired_onesample and df_c["paired_q"].notna().any() else (min_q if is_paired_design else np.nan)
        c_meta.append({
            "contrast_id": cid, "cohort": "GSE294755", "description": desc,
            "n_a": xa.shape[1], "n_b": xb.shape[1], "paired_design": is_paired_design,
            "m_tested": m, "m_panel": mp,
            "n_welch_q05": n_wq05,
            "n_welch_p05": n_wp05,
            "n_panel_q05": int((df_c["q_panel"] < 0.05).sum()),
            "n_paired_q05": n_pq05,
            "n_paired_p05": n_pp05,
            "min_bh_q": min_q,
            "min_paired_q": min_pq,
            "raw_sensitivity_rho": rho_raw,
            "within_group_rep_r": rep_r,
            "raw_within_group_rep_r": raw_rep_r,
            "deseq2_n_pos_genes": 0, "deseq2_sf_gm": np.nan,
            "proteasome_n_tested": n_pt, "proteasome_n_down": n_pd,
            "proteasome_median_log2fc": p_med,
            "proteasome_perm_p_two": perm_p2,
            "proteasome_perm_p_one": perm_p1,
        })
        print(
            f"  {cid}: n={xa.shape[1]} vs {xb.shape[1]} (paired={is_paired_design}), m={m}, "
            f"welch_q<0.05={n_wq05} (min_q={min_q:.4f}), paired_q<0.05={n_pq05}, "
            f"p<0.05={n_pp05 if run_paired_onesample else n_wp05}, raw_QN_rho={rho_raw:.3f}, "
            f"proteasome={n_pd}/{n_pt} (med {p_med:+.4f}, perm_p={perm_p2:.4g})"
        )
    return sample_rows, c_meta, res_frames, genes


def audit_gse291310():
    """Audit GSE291310 primary human Th2 cells exposed to 1 mM L-Phe vs Vehicle (5 donors x Act/NotAct, N=20, Kallisto est_counts -> HGNC -> DESeq2)."""
    xml_q = (
        '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query>'
        '<Query virtualSchemaName="default" formatter="TSV" header="1" uniqueRows="1" datasetConfigVersion="0.6">'
        '<Dataset name="hsapiens_gene_ensembl" interface="default">'
        '<Attribute name="ensembl_transcript_id"/><Attribute name="ensembl_gene_id"/><Attribute name="hgnc_symbol"/>'
        '</Dataset></Query>'
    )
    bm_path = fetch("https://www.ensembl.org/biomart/martservice?query=" + quote(xml_q), "geo/ensembl_tx2gene.tsv")
    tx2g_df = pd.read_csv(bm_path, sep="\t").dropna(subset=["HGNC symbol"])
    tx2g_df = tx2g_df[tx2g_df["HGNC symbol"].astype(str).str.strip() != ""]
    tx2g = dict(zip(tx2g_df["Transcript stable ID"].astype(str), tx2g_df["HGNC symbol"].astype(str)))

    raw_tar = fetch(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE291nnn/GSE291310/suppl/GSE291310_RAW.tar",
        "geo/GSE291310_RAW.tar",
    )
    sample_counts = {}
    sample_meta_raw = []
    with tarfile.open(raw_tar) as tf:
        for member in sorted(tf.getmembers(), key=lambda x: x.name):
            m = re.match(r"(GSM\d+)_(D\d+)_(Phe|Veh)_(Act|NotAct)\.txt\.gz$", member.name)
            if not m:
                continue
            gsm, donor, trt, act = m.groups()
            fobj = tf.extractfile(member)
            df = pd.read_csv(fobj, sep="\t", compression="gzip", usecols=["target_id", "est_counts"])
            df["tx"] = df["target_id"].astype(str).str.split(".").str[0]
            df["gene"] = df["tx"].map(tx2g)
            df = df.dropna(subset=["gene"])
            gsum = df.groupby("gene", sort=True)["est_counts"].sum()
            sample_counts[gsm] = gsum
            sample_meta_raw.append((gsm, donor, trt, act, f"{donor}_{trt}_{act}"))

    gsms = [x[0] for x in sample_meta_raw]
    mat_df = pd.DataFrame({g: sample_counts[g] for g in gsms}).fillna(0.0)
    # Round Kallisto est_counts to nearest non-negative integer for standard upstream DESeq2 median-of-ratios (also verify sensitivity vs unrounded raw)
    counts_raw = np.rint(mat_df.to_numpy(dtype=float)).astype(float)
    # Filter to expressed genes (total count >= 10 across 20 libraries)
    keep = counts_raw.sum(axis=1) >= 10
    genes = mat_df.index[keep].tolist()
    counts = counts_raw[keep]
    sf, n_pos, gm = deseq2_size_factors(counts)
    X_norm = np.log2(counts / sf[None, :] + 1.0)
    X_raw = np.log2(counts + 1.0)

    groups = [f"{trt}_{act}" for _, _, trt, act, _ in sample_meta_raw]
    rep_r = mean_within_group_corr(X_norm, groups)
    sample_rows = []
    for j, (gsm, donor, trt, act, title) in enumerate(sample_meta_raw):
        sample_rows.append({
            "cohort": "GSE291310",
            "sample_id": gsm,
            "sample_title": title,
            "tissue_model": "Healthy-donor primary human Th2 cells (Kallisto RNA-seq)",
            "group": f"{trt}_{act}",
            "genotype_stratum": act,
            "treatment_arm": "1mM_L_Phe_atop_RPMI" if trt == "Phe" else "Vehicle_RPMI",
            "donor_or_rep": donor,
            "library_size_or_median": float(counts[:, j].sum()),
            "deseq2_size_factor": float(sf[j]),
            "raw_median_log2_signal": float(np.median(X_raw[:, j])),
        })

    # Ensure matched donor order D1..D5 for paired sensitivity test
    donors = ["D1", "D2", "D3", "D4", "D5"]
    lookup = {(donor, trt, act): j for j, (_, donor, trt, act, _) in enumerate(sample_meta_raw)}
    c_meta, res_frames = [], []
    for act, cid, desc in [
        ("Act", "GSE291310_Act_Phe1mM_vs_Veh", "Healthy-donor activated primary human Th2 cells: +1 mM L-Phe atop RPMI baseline vs Vehicle (5 paired donors)"),
        ("NotAct", "GSE291310_NotAct_Phe1mM_vs_Veh", "Healthy-donor unactivated primary human Th2 cells: +1 mM L-Phe atop RPMI baseline vs Vehicle (5 paired donors)"),
    ]:
        ia = [lookup[(d, "Phe", act)] for d in donors]
        ib = [lookup[(d, "Veh", act)] for d in donors]
        df_c, m, mp, rho_raw = welch_contrast(genes, X_norm[:, ia], X_norm[:, ib], X_raw[:, ia], X_raw[:, ib], paired=True)
        df_c.insert(0, "contrast_id", cid)
        res_frames.append(df_c)
        n_pt, n_pd, p_med, perm_p2, perm_p1 = proteasome_permutation_stats(df_c)
        c_meta.append({
            "contrast_id": cid, "cohort": "GSE291310", "description": desc,
            "n_a": len(ia), "n_b": len(ib), "paired_design": True,
            "m_tested": m, "m_panel": mp,
            "n_welch_q05": int((df_c["bh_q"] < 0.05).sum()),
            "n_welch_p05": int((df_c["welch_p"] < 0.05).sum()),
            "n_panel_q05": int((df_c["q_panel"] < 0.05).sum()),
            "n_paired_q05": int((df_c["paired_q"] < 0.05).sum()),
            "n_paired_p05": int((df_c["paired_p"] < 0.05).sum()),
            "min_bh_q": float(df_c["bh_q"].min()) if df_c["bh_q"].notna().any() else np.nan,
            "min_paired_q": float(df_c["paired_q"].min()) if df_c["paired_q"].notna().any() else np.nan,
            "raw_sensitivity_rho": rho_raw,
            "within_group_rep_r": rep_r, "raw_within_group_rep_r": mean_within_group_corr(X_raw, groups),
            "deseq2_n_pos_genes": n_pos, "deseq2_sf_gm": gm,
            "proteasome_n_tested": n_pt, "proteasome_n_down": n_pd,
            "proteasome_median_log2fc": p_med,
            "proteasome_perm_p_two": perm_p2,
            "proteasome_perm_p_one": perm_p1,
        })
        print(f"  {cid}: n=5 vs 5, m={m}, welch_q<0.05={int((df_c['bh_q']<0.05).sum())}, paired_q<0.05={int((df_c['paired_q']<0.05).sum())}, panel_q<0.05={int((df_c['q_panel']<0.05).sum())}, raw_rho={rho_raw:.3f}")
    return sample_rows, c_meta, res_frames, genes


def audit_gse307519():
    """Audit GSE307519 cytokine-mix-stimulated human CCD-18Co colonic myofibroblasts treated with Belinostat or GSK-J4 vs DMSO (4 vs 4; Kallisto unnormalized counts -> DESeq2)."""
    p_cnt = fetch(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE307nnn/GSE307519/suppl/GSE307519_processed_bulkRNAseq_cytokine_epigenetic_treatments.csv.gz",
        "geo/GSE307519_counts.csv.gz",
    )
    df = pd.read_csv(p_cnt).rename(columns={"Unnamed: 0": "gene"})
    df["gene"] = df["gene"].astype(str).str.strip()
    cols = [c for c in df.columns if c != "gene"]
    # Round Kallisto unnormalized gene-level counts to nearest integer for upstream DESeq2 median-of-ratios
    counts_raw = np.rint(df[cols].to_numpy(dtype=float)).astype(float)
    keep = counts_raw.sum(axis=1) >= 10
    genes = df["gene"].to_numpy()[keep].tolist()
    counts = counts_raw[keep]
    sf, n_pos, gm = deseq2_size_factors(counts)
    X_norm = np.log2(counts / sf[None, :] + 1.0)
    X_raw = np.log2(counts + 1.0)

    def grp_of(col):
        if "Belinostat" in col:
            return "Combo_Belinostat"
        if "GSKJ4" in col:
            return "Combo_GSKJ4"
        if "Combo_DMSO" in col:
            return "Combo_DMSO"
        return "Unstim_DMSO"

    groups = [grp_of(c) for c in cols]
    rep_r = mean_within_group_corr(X_norm, groups)
    sample_rows = []
    for j, col in enumerate(cols):
        g = groups[j]
        sample_rows.append({
            "cohort": "GSE307519",
            "sample_id": col,
            "sample_title": col,
            "tissue_model": "Cytokine-mix-stimulated CCD-18Co colonic myofibroblasts (Kallisto RNA-seq)" if g.startswith("Combo") else "Unstimulated CCD-18Co colonic myofibroblasts (Kallisto RNA-seq)",
            "group": g,
            "genotype_stratum": "Cytokine_combo" if g.startswith("Combo") else "Unstimulated",
            "treatment_arm": g.split("_")[-1],
            "donor_or_rep": col.split("_")[0],
            "library_size_or_median": float(counts[:, j].sum()),
            "deseq2_size_factor": float(sf[j]),
            "raw_median_log2_signal": float(np.median(X_raw[:, j])),
        })

    def idx_of(gname):
        return [i for i, g in enumerate(groups) if g == gname]

    c_meta, res_frames = [], []
    for cid, desc, ga, gb in [
        ("GSE307519_Belinostat_vs_DMSO", "Cytokine-mix-stimulated CCD-18Co colonic myofibroblasts: Belinostat vs DMSO (4 vs 4)", "Combo_Belinostat", "Combo_DMSO"),
        ("GSE307519_GSKJ4_vs_DMSO", "Cytokine-mix-stimulated CCD-18Co colonic myofibroblasts: GSK-J4 vs DMSO (4 vs 4)", "Combo_GSKJ4", "Combo_DMSO"),
        ("GSE307519_Belinostat_vs_GSKJ4", "Cytokine-mix-stimulated CCD-18Co colonic myofibroblasts: Belinostat vs GSK-J4 direct contrast (4 vs 4)", "Combo_Belinostat", "Combo_GSKJ4"),
        ("GSE307519_ComboDMSO_vs_Unstim", "CCD-18Co colonic myofibroblasts: Cytokine mix (Combo_DMSO) vs Unstimulated (4 vs 4)", "Combo_DMSO", "Unstim_DMSO"),
    ]:
        ia, ib = idx_of(ga), idx_of(gb)
        df_c, m, mp, rho_raw = welch_contrast(genes, X_norm[:, ia], X_norm[:, ib], X_raw[:, ia], X_raw[:, ib])
        df_c.insert(0, "contrast_id", cid)
        res_frames.append(df_c)
        n_pt, n_pd, p_med, perm_p2, perm_p1 = proteasome_permutation_stats(df_c)
        c_meta.append({
            "contrast_id": cid, "cohort": "GSE307519", "description": desc,
            "n_a": len(ia), "n_b": len(ib), "paired_design": False,
            "m_tested": m, "m_panel": mp,
            "n_welch_q05": int((df_c["bh_q"] < 0.05).sum()),
            "n_welch_p05": int((df_c["welch_p"] < 0.05).sum()),
            "n_panel_q05": int((df_c["q_panel"] < 0.05).sum()),
            "n_paired_q05": 0,
            "n_paired_p05": 0,
            "min_bh_q": float(df_c["bh_q"].min()) if df_c["bh_q"].notna().any() else np.nan,
            "min_paired_q": np.nan,
            "raw_sensitivity_rho": rho_raw,
            "within_group_rep_r": rep_r, "raw_within_group_rep_r": mean_within_group_corr(X_raw, groups),
            "deseq2_n_pos_genes": n_pos, "deseq2_sf_gm": gm,
            "proteasome_n_tested": n_pt, "proteasome_n_down": n_pd,
            "proteasome_median_log2fc": p_med,
            "proteasome_perm_p_two": perm_p2,
            "proteasome_perm_p_one": perm_p1,
        })
        print(f"  {cid}: n=4 vs 4, m={m}, welch_q<0.05={int((df_c['bh_q']<0.05).sum())}, p<0.05={int((df_c['welch_p']<0.05).sum())}, panel_q<0.05={int((df_c['q_panel']<0.05).sum())}, raw_rho={rho_raw:.3f}, proteasome={n_pd}/{n_pt} (med {p_med:+.4f}, perm_p={perm_p2:.4g})")
    return sample_rows, c_meta, res_frames, genes


def main():
    ot_rows = query_open_targets()
    cv_rows = query_clinvar_verified()
    pd.DataFrame(ot_rows + cv_rows).to_csv(ROOT / "pah_genetic_variants.csv", index=False, float_format="%.6g")

    print("\nAuditing human functional genomics cohorts...")
    s1, c1, r1, g1 = audit_gse294755()
    s2, c2, r2, g2 = audit_gse291310()
    s3, c3, r3, g3 = audit_gse307519()

    pd.DataFrame(s1 + s2 + s3).to_csv(ROOT / "geo_pah_samples.csv", index=False, float_format="%.6g")
    pd.DataFrame(c1 + c2 + c3).to_csv(ROOT / "geo_pah_contrasts.csv", index=False, float_format="%.6g")

    gene_meta = []
    for coh, glist in [("GSE294755", g1), ("GSE291310", g2), ("GSE307519", g3)]:
        for sym in glist:
            gene_meta.append({
                "cohort": coh,
                "gene_symbol": sym,
                "in_panel": sym in PANEL_SET,
                "in_proteasome": sym in PROTEASOME_GENES,
                "in_benchmark": sym in EXTRA_BENCHMARK,
            })
    pd.DataFrame(gene_meta).to_csv(ROOT / "geo_pah_genes.csv", index=False)

    all_res = pd.concat(r1 + r2 + r3, ignore_index=True)
    # Headline table: 24-gene panel + pathway benchmark genes (full detail)
    hl_mask = all_res["gene_symbol"].isin(PANEL_SET | EXTRA_BENCHMARK)
    all_res[hl_mask].to_csv(ROOT / "geo_pah_headline.csv", index=False, float_format="%.6g")

    # Compact full-matrix audit table (< 35 MB)
    compact_cols = ["contrast_id", "gene_symbol", "log2fc", "ci_lo", "ci_hi", "welch_p", "bh_q", "q_panel", "mw_p", "paired_p", "paired_q"]
    all_res[compact_cols].to_csv(ROOT / "geo_pah_audit_results.csv", index=False, float_format="%.6g")

    sz_mb = (ROOT / "geo_pah_audit_results.csv").stat().st_size / (1024 * 1024)
    print(f"\nWrote all genetics & GEO tables cleanly. geo_pah_audit_results.csv = {sz_mb:.2f} MB ({len(all_res):,} rows).")


if __name__ == "__main__":
    main()
