"""Open Targets direct target-level genetics, UniProt-verified ClinVar alleles, and 2025-2026 human AATD multi-omics audit (GSE344995, GSE277810, GSE291638, GSE337858)."""
import csv
import gzip
import json
import re
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu, pearsonr, spearmanr, t as student_t, ttest_ind, ttest_rel

from primary import ROOT, eutil, esearch, fetch

SIGNAL_PEPTIDE = 24

PANEL = [
    ("SERPINA1", "ENSG00000197249", "P01009", "Serpin target"),
    ("ELANE", "ENSG00000197561", "P08246", "Neutrophil protease"),
    ("PRTN3", "ENSG00000196415", "P24158", "Neutrophil protease"),
    ("CTSG", "ENSG00000100448", "P08311", "Neutrophil protease"),
    ("HSPA5", "ENSG00000044574", "P11021", "ER chaperone / UPR"),
    ("HSP90B1", "ENSG00000166598", "P14625", "ER chaperone / UPR"),
    ("DDIT3", "ENSG00000175197", "P35638", "ER stress / UPR"),
    ("XBP1", "ENSG00000100219", "P17861", "ER stress / UPR"),
    ("ERN1", "ENSG00000178607", "O75460", "ER stress / UPR"),
    ("EDEM1", "ENSG00000134109", "Q92611", "ERAD / quality control"),
    ("LMAN1", "ENSG00000074695", "P49257", "ER-Golgi cargo receptor"),
    ("MAN1B1", "ENSG00000177239", "Q9UKM7", "ERAD / quality control"),
    ("ATF6", "ENSG00000118217", "P18850", "ER stress / UPR"),
    ("SQSTM1", "ENSG00000161011", "Q13501", "Autophagy / clearance"),
    ("BECN1", "ENSG00000126581", "Q14457", "Autophagy / clearance"),
    ("IL6", "ENSG00000136244", "P05231", "Inflammatory cytokine"),
    ("CXCL8", "ENSG00000169429", "P10145", "Inflammatory cytokine"),
    ("TNF", "ENSG00000232810", "P01375", "Inflammatory cytokine"),
    ("CCL2", "ENSG00000108691", "P13500", "Inflammatory cytokine"),
    ("COL1A1", "ENSG00000108821", "P02452", "Hepatic fibrosis"),
    ("TIMP1", "ENSG00000102265", "P01033", "Hepatic fibrosis"),
    ("TGFB1", "ENSG00000105329", "P01137", "Hepatic fibrosis"),
    ("SERPINA3", "ENSG00000196136", "P01011", "Serpin paralog"),
    ("SERPINB1", "ENSG00000021355", "P30740", "Serpin paralog"),
]
PANEL_GENES = [g for g, _, _, _ in PANEL]
PANEL_SET = set(PANEL_GENES)
PANEL_ENSEMBL_TO_SYM = {e: g for g, e, _, _ in PANEL}
# Also include ZFP57 (highlighted in PMID 43059419) for methylation probe tracking
METH_PANEL_SET = PANEL_SET | {"ZFP57"}

DISEASES = [
    ("MONDO_0013282", "alpha 1-antitrypsin deficiency"),
    ("MONDO_0004849", "pulmonary emphysema"),
    ("MONDO_0005155", "cirrhosis of liver"),
]

AA3 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
    "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
    "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "*",
}
P_RE = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|Ter|\*|fs|del|dup|ins)[^)]*\)")


def query_open_targets():
    """Query Open Targets direct target-disease scores (enableIndirect: false) directly by panel Ensembl IDs (zero pagination loss)."""
    q_ver = "query { meta { apiVersion { x y z } dataVersion { year month } } }"
    ver_obj = json.loads(fetch("https://api.platform.opentargets.org/api/v4/graphql", "ot/meta.json", post={"query": q_ver}).read_text())
    dv = ver_obj["data"]["meta"]["dataVersion"]
    release = f"{dv['year']}.{int(dv['month']):02d}"

    # Fetch exact disease names and total direct-target counts per disease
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

    # Query all 24 panel targets directly with per-disease BFilter (avoids disease-level pagination drift)
    q_targets = """
    query($ids: [String!]!) {
      targets(ensemblIds: $ids) {
        id approvedSymbol
        MONDO_0013282: associatedDiseases(enableIndirect: false, BFilter: "MONDO_0013282", page: {index: 0, size: 20}) {
          count rows { disease { id name } score datatypeScores { id score } }
        }
        MONDO_0004849: associatedDiseases(enableIndirect: false, BFilter: "MONDO_0004849", page: {index: 0, size: 20}) {
          count rows { disease { id name } score datatypeScores { id score } }
        }
        MONDO_0005155: associatedDiseases(enableIndirect: false, BFilter: "MONDO_0005155", page: {index: 0, size: 20}) {
          count rows { disease { id name } score datatypeScores { id score } }
        }
      }
    }
    """
    t_payload = json.loads(fetch(
        "https://api.platform.opentargets.org/api/v4/graphql",
        "ot/panel_targets_direct.json",
        post={"query": q_targets, "variables": {"ids": [ens for _, ens, _, _ in PANEL]}},
    ).read_text())
    t_by_ens = {t["id"]: t for t in t_payload["data"]["targets"]}

    rows = []
    for efo_id, _ in DISEASES:
        dis_name, total_direct = dis_meta[efo_id]
        for sym, ens, uni, cat in PANEL:
            t_rec = t_by_ens.get(ens, {})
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
            })
    n_present = sum(1 for r in rows if r["has_direct_row"])
    print(f"Open Targets {release}: queried all {len(PANEL)} panel Ensembl IDs directly x {len(DISEASES)} diseases ({n_present}/{len(rows)} direct rows, zero pagination loss).")
    return rows


def _is_strict_pathogenic(desc: str) -> bool:
    """Accept strict Pathogenic / Likely pathogenic germline classifications (including '; risk factor' / ', low penetrance') while excluding conflicts, VUS, and benign."""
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


def query_clinvar_verified():
    """Paginated ClinVar search (retmax=500) for strict Pathogenic/Likely pathogenic germline protein alleles verified against UniProt."""
    rows = []
    for sym, ens, uni, cat in PANEL:
        u_obj = json.loads(fetch(f"https://rest.uniprot.org/uniprotkb/{uni}.json", f"uniprot/{uni}.json").read_text())
        seq = u_obj["sequence"]["value"]

        term = f'{sym}[gene] AND ("clinsig pathogenic"[Properties] OR "clinsig likely pathogenic"[Properties])'
        # Paginated esearch with retmax=500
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

        verified = []
        for chunk_i in range(0, len(all_ids), 200):
            chunk = all_ids[chunk_i : chunk_i + 200]
            if not chunk:
                continue
            es_path = eutil("esummary", f"clinvar/{sym}_sum_{chunk_i}.json", db="clinvar", id=",".join(chunk), retmode="json")
            res = json.loads(es_path.read_text()).get("result", {})
            for cid in chunk:
                rec = res.get(str(cid))
                if not isinstance(rec, dict):
                    continue
                # Strict germline pathogenic / likely pathogenic filter excluding conflicting classifications
                gc = rec.get("germline_classification") or {}
                desc = (gc.get("description") or "").strip()
                if not _is_strict_pathogenic(desc):
                    continue
                # Ensure exact gene match (exclude multi-gene CNVs spanning neighboring genes)
                rec_genes = {g.get("symbol") for g in rec.get("genes") or [] if isinstance(g, dict)}
                if rec_genes != {sym}:
                    continue
                title = rec.get("title") or ""
                m = P_RE.search(title)
                if not m:
                    continue
                ref3, pos_s, alt3 = m.group(1), m.group(2), m.group(3)
                pos = int(pos_s)
                ref1 = AA3.get(ref3)
                if not ref1 or pos < 1 or pos > len(seq) or seq[pos - 1] != ref1:
                    continue
                traits = "; ".join(sorted({
                    t.get("trait_name", "")
                    for t in (gc.get("trait_set") or [])
                    if isinstance(t, dict) and t.get("trait_name") and t.get("trait_name").lower() != "not provided"
                }))
                mature_pos = (pos - SIGNAL_PEPTIDE) if (sym == "SERPINA1" and pos > SIGNAL_PEPTIDE) else ""
                mature_chg = f"p.{ref3}{pos - SIGNAL_PEPTIDE}{alt3}" if (sym == "SERPINA1" and pos > SIGNAL_PEPTIDE) else ""
                verified.append({
                    "record": "clinvar_variant",
                    "gene": sym,
                    "ensembl_id": ens,
                    "uniprot": uni,
                    "pathway_group": cat,
                    "clinvar_total_hits": total_hits,
                    "clinvar_accession": rec.get("accession_version") or rec.get("accession") or "",
                    "variation_id": str(cid),
                    "clinical_significance": gc.get("description") or "",
                    "review_status": gc.get("review_status") or "",
                    "uniprot_position": pos,
                    "uniprot_change": f"p.{ref3}{pos}{alt3}",
                    "mature_aat_position": mature_pos,
                    "mature_aat_change": mature_chg,
                    "title": title,
                    "traits": traits,
                })
        # Deduplicate by (gene, clinvar_accession)
        dedup = {r["clinvar_accession"]: r for r in verified}
        rows.extend(sorted(dedup.values(), key=lambda x: (x["uniprot_position"], x["clinvar_accession"])))
        print(f"  ClinVar {sym} ({uni}, len={len(seq)}): {total_hits} raw hits -> {len(dedup)} strict UniProt-verified protein alleles")
    return rows


def deseq2_size_factors(counts: np.ndarray) -> tuple[np.ndarray, int]:
    """Exact upstream DESeq2 median-of-ratios size factors WITHOUT geometric-mean-1 rescaling."""
    pos_mask = np.all(counts > 0, axis=1)
    n_pos = int(pos_mask.sum())
    if n_pos < 10:
        raise ValueError(f"Too few strictly positive genes ({n_pos}) for DESeq2 size factors")
    sub = counts[pos_mask].astype(float)
    log_geo = np.mean(np.log(sub), axis=1, keepdims=True)
    ratios = np.exp(np.log(sub) - log_geo)
    sf = np.median(ratios, axis=0)
    return sf, n_pos


def welch_matrix_contrast(mat: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray, panel_mask: np.ndarray):
    """Vectorized Welch two-sided t-test, exact Welch-Satterthwaite 95% CIs, Mann-Whitney on panel, and BH FDR (full & panel)."""
    A = mat[:, idx_a].astype(float)
    B = mat[:, idx_b].astype(float)
    na, nb = A.shape[1], B.shape[1]
    ma = np.mean(A, axis=1)
    mb = np.mean(B, axis=1)
    diff = ma - mb
    va = np.var(A, axis=1, ddof=1)
    vb = np.var(B, axis=1, ddof=1)
    se2 = va / na + vb / nb
    zero_var = (se2 <= 0) | (~np.isfinite(se2))

    se = np.where(zero_var, np.nan, np.sqrt(se2))
    tstat = np.where(zero_var, np.nan, diff / se)
    num = se2 ** 2
    den = (va / na) ** 2 / max(na - 1, 1) + (vb / nb) ** 2 / max(nb - 1, 1)
    df = np.where(zero_var | (den <= 0), np.nan, num / den)
    pval = np.full(len(diff), np.nan)
    ci_lo = np.full(len(diff), np.nan)
    ci_hi = np.full(len(diff), np.nan)
    valid = ~zero_var & np.isfinite(df) & (df > 0)
    if np.any(valid):
        pval[valid] = 2.0 * student_t.sf(np.abs(tstat[valid]), df[valid])
        tcrit = student_t.ppf(0.975, df[valid])
        ci_lo[valid] = diff[valid] - tcrit * se[valid]
        ci_hi[valid] = diff[valid] + tcrit * se[valid]
    # Zero-variance rows explicitly set to NaN before BH adjustment
    diff_out = np.where(valid, diff, np.nan)
    q_full = np.full(len(diff), np.nan)
    if np.any(valid):
        q_full[valid] = false_discovery_control(pval[valid])
    q_panel = np.full(len(diff), np.nan)
    valid_panel = valid & panel_mask
    if np.any(valid_panel):
        q_panel[valid_panel] = false_discovery_control(pval[valid_panel])

    mw_p = np.full(len(diff), np.nan)
    for i in np.where(valid_panel)[0]:
        try:
            mw_p[i] = float(mannwhitneyu(A[i], B[i], alternative="two-sided").pvalue)
        except ValueError:
            mw_p[i] = np.nan

    return {
        "mean_a": ma, "mean_b": mb, "difference": diff_out,
        "ci_low": ci_lo, "ci_high": ci_hi, "t_stat": tstat, "df": df,
        "p_value": pval, "q_full": q_full, "q_panel": q_panel, "mw_p": mw_p,
        "m_full": int(valid.sum()), "m_panel": int(valid_panel.sum()),
        "zero_var_excluded": int((~valid).sum()),
    }


def parse_series_matrix_meta(path):
    """Parse sample-level metadata rows from a GEO series_matrix.txt.gz file."""
    rows = defaultdict(list)
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Sample_"):
                parts = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")]
                rows[parts[0]].append(parts[1:])
            elif line.startswith("!series_matrix_table_begin"):
                break
    return rows


def build_ensembl_symbol_map(gse29_map: dict[str, str], gse27_map: dict[str, str]) -> dict[str, str]:
    merged = {}
    merged.update(gse29_map)
    merged.update(gse27_map)
    merged.update(PANEL_ENSEMBL_TO_SYM)
    return merged


def audit_rnaseq_cohorts():
    """Audit GSE344995 (SAHA/CBZ iPSC-HLCs), GSE277810 (HepG2 3'UTR APA stress), and GSE291638 (AATD neutrophils/EVs)."""
    sample_rows = []
    contrast_rows = []
    gene_rows = []
    headline_rows = []
    result_rows = []
    contrast_id = 0

    # --- Load GSE291638 first so its full Ensembl->symbol map is available for GSE344995 ---
    sm29 = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE291nnn/GSE291638/matrix/GSE291638_series_matrix.txt.gz", "geo/GSE291638_series_matrix.txt.gz")
    raw29 = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE291nnn/GSE291638/suppl/GSE291638_RAW.tar", "geo/GSE291638_RAW.tar")
    m29 = parse_series_matrix_meta(sm29)
    gsms29 = m29["!Sample_geo_accession"][0]
    titles29 = m29["!Sample_title"][0]
    chars29 = m29["!Sample_characteristics_ch1"]

    meta29 = []
    for i, gsm in enumerate(gsms29):
        ch = {c[i].split(": ", 1)[0].lower(): c[i].split(": ", 1)[1] for c in chars29 if ": " in c[i]}
        meta29.append({
            "gse": "GSE291638", "gsm": gsm, "sample_label": titles29[i],
            "group": "AATD_ZZ" if ch.get("genotype") == "ZZ" else "Healthy_MM",
            "genotype": ch.get("genotype", ""), "tissue_char": ch.get("tissue", ""),
            "sex": ch.get("sex", ""), "age": ch.get("age", ""), "pathology": ch.get("pathology", ""),
            "note": "GEO characteristics list tissue: plasma whereas overall_design specifies isolated blood neutrophils (PMID 41613853)",
        })

    g29_series = {}
    g29_sym_map = {}
    g29_row_counts = {}
    with tarfile.open(raw29, "r") as tf:
        for member in sorted(tf.getmembers(), key=lambda x: x.name):
            if not member.name.endswith(".txt.gz"):
                continue
            gsm = member.name.split("_")[0]
            with gzip.open(tf.extractfile(member), "rt", errors="replace") as fh:
                df_s = pd.read_csv(fh, sep="\t", usecols=[0, 6, 7])
            df_s.columns = ["ensembl", "symbol", "count"]
            df_s["ensembl"] = df_s["ensembl"].astype(str)
            g29_row_counts[gsm] = len(df_s)
            for e, s in zip(df_s["ensembl"], df_s["symbol"].fillna("").astype(str)):
                if s and s != "NA":
                    g29_sym_map[e.split(".")[0]] = s
            g29_series[gsm] = df_s.groupby("ensembl", sort=False)["count"].sum()

    all_g29_ids = [set(s.index) for s in g29_series.values()]
    common_g29 = sorted(set.intersection(*all_g29_ids))
    union_g29 = set.union(*all_g29_ids)
    diff_g29 = sorted(union_g29 - set(common_g29))
    print(f"  GSE291638 per-sample featureCounts rows: {g29_row_counts} | common={len(common_g29)} | differing={diff_g29}", flush=True)
    g29_order = common_g29
    mat29_raw = np.column_stack([g29_series[r["gsm"]].loc[g29_order].to_numpy(dtype=float) for r in meta29])
    assert np.allclose(mat29_raw, np.round(mat29_raw)), "GSE291638 counts are not integers"
    sf29, npos29 = deseq2_size_factors(mat29_raw)
    mat29_norm = np.log2(mat29_raw / sf29[None, :] + 1.0)
    mat29_unnorm = np.log2(mat29_raw + 1.0)
    for i, r in enumerate(meta29):
        r["raw_file_rows"] = g29_row_counts[r["gsm"]]
        r["total_counts"] = int(mat29_raw[:, i].sum())
        r["detected_genes"] = int((mat29_raw[:, i] > 0).sum())
        r["deseq2_size_factor"] = float(sf29[i])
        sample_rows.append(r)

    # --- Load GSE277810 (HepG2 SERPINA1 3'UTR APA stress) ---
    sm27 = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE277nnn/GSE277810/matrix/GSE277810_series_matrix.txt.gz", "geo/GSE277810_series_matrix.txt.gz")
    f27_wt = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE277nnn/GSE277810/suppl/GSE277810_2024-8-30_LackeyLabHepG2_genedata.txt.gz", "geo/GSE277810_2024-8-30_LackeyLabHepG2_genedata.txt.gz")
    f27_mut = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE277nnn/GSE277810/suppl/GSE277810_2024-8-30_APAmut_genedata.txt.gz", "geo/GSE277810_2024-8-30_APAmut_genedata.txt.gz")
    m27 = parse_series_matrix_meta(sm27)
    for i, gsm in enumerate(m27["!Sample_geo_accession"][0]):
        ch = {c[i].split(": ", 1)[0].lower(): c[i].split(": ", 1)[1] for c in m27["!Sample_characteristics_ch1"] if ": " in c[i]}
        sample_rows.append({
            "gse": "GSE277810", "gsm": gsm, "sample_label": m27["!Sample_title"][0][i],
            "group": f"{ch.get('genotype', '')}_{ch.get('treatment', '')}",
            "genotype": ch.get("genotype", ""), "tissue_char": ch.get("tissue", ""),
            "note": "GEO series has 49 GSMs (25 WT, 24 APA-CRISPR) vs 47 processed columns (24 WT, 23 APA-CRISPR; pooled 0h controls without GSM IDs)",
        })

    df27_wt = pd.read_csv(f27_wt, sep="\t")
    df27_mut = pd.read_csv(f27_mut, sep="\t")
    g27_sym_map = {}
    for df_tmp in (df27_wt, df27_mut):
        for eid, gnm in zip(df_tmp["gene_id"].astype(str), df_tmp["gene_name"].fillna("").astype(str)):
            if gnm:
                g27_sym_map[eid.split(".")[0]] = gnm

    # Pivot WT (24 cols) and APAmut (23 cols) on common Ensembl gene_id (stripped version)
    for df_tmp in (df27_wt, df27_mut):
        df_tmp["ens_base"] = df_tmp["gene_id"].astype(str).str.split(".").str[0]
    p_wt = df27_wt.pivot_table(index="ens_base", columns="sample", values="expression", aggfunc="mean")
    p_mut = df27_mut.pivot_table(index="ens_base", columns="sample", values="expression", aggfunc="mean")
    wt_grp = df27_wt.drop_duplicates("sample").set_index("sample")["group"].to_dict()
    mut_grp = df27_mut.drop_duplicates("sample").set_index("sample")["group"].to_dict()

    # Prefix sample names to combine WT + APAmut on intersecting genes for direct genotype contrast
    p_wt_ren = p_wt.rename(columns={c: f"WT::{c}" for c in p_wt.columns})
    p_mut_ren = p_mut.rename(columns={c: f"APAmut::{c}" for c in p_mut.columns})
    common27 = sorted(set(p_wt.index) & set(p_mut.index))
    mat27_lin = pd.concat([p_wt_ren.loc[common27], p_mut_ren.loc[common27]], axis=1)
    mat27_log = np.log2(mat27_lin.to_numpy(dtype=float) + 1.0)
    cols27 = list(mat27_lin.columns)
    grps27 = [f"WT::{wt_grp[c.split('::', 1)[1]]}" if c.startswith("WT::") else f"APAmut::{mut_grp[c.split('::', 1)[1]]}" for c in cols27]

    # --- Load GSE344995 (SAHA & CBZ in PiZZ iPSC-HLCs) ---
    sm34 = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE344nnn/GSE344995/matrix/GSE344995_series_matrix.txt.gz", "geo/GSE344995_series_matrix.txt.gz")
    f34 = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE344nnn/GSE344995/suppl/GSE344995_normalized_data_saha.txt.gz", "geo/GSE344995_normalized_data_saha.txt.gz")
    m34 = parse_series_matrix_meta(sm34)
    df34 = pd.read_csv(f34, sep="\t")
    ens_sym = build_ensembl_symbol_map(g29_sym_map, g27_sym_map)

    # Reconcile minor naming difference ctrl_DMSO1..3 (GSM title) vs ctrl_DMSO_1..3 (table columns)
    col_map_34 = {c.replace("_", "").lower(): c for c in df34.columns[1:]}
    meta34 = []
    for i, gsm in enumerate(m34["!Sample_geo_accession"][0]):
        title = m34["!Sample_title"][0][i]
        ch = {c[i].split(": ", 1)[0].lower(): c[i].split(": ", 1)[1] for c in m34["!Sample_characteristics_ch1"] if ": " in c[i]}
        col_name = col_map_34[title.replace("_", "").lower()]
        donor = title.split("_")[0]
        trt = ch.get("treatment", "")
        geno = ch.get("genotype", "")
        grp = "Ctrl_DMSO" if geno == "control" else ("AATD_DMSO" if "DMSO" in trt else f"AATD_{trt}")
        rec = {
            "gse": "GSE344995", "gsm": gsm, "sample_label": title, "matrix_column": col_name,
            "donor_line": donor, "group": grp, "genotype": geno, "treatment": trt,
            "tissue_char": ch.get("cell type", ""),
            "note": "Log2-scale normalized expression matrix (-4.71 to 15.57); 2 PiZZ patient lines (UKA4, UKA6) + 1 control line",
        }
        meta34.append(rec)
        sample_rows.append(rec)

    mat34 = df34[[r["matrix_column"] for r in meta34]].to_numpy(dtype=float)
    ens34 = df34["ENSEMBLID"].astype(str).tolist()
    sym34 = [ens_sym.get(e.split(".")[0], "") for e in ens34]

    # Build unified gene table across all three RNA-seq cohorts
    def register_genes(gse, ens_list, sym_list):
        start_ix = len(gene_rows)
        for j, (e, s) in enumerate(zip(ens_list, sym_list)):
            gene_rows.append({
                "gene_ix": start_ix + j, "gse": gse,
                "ensembl_id": e, "gene": s, "is_panel": s in PANEL_SET,
            })
        return np.arange(start_ix, start_ix + len(ens_list)), np.array([s in PANEL_SET for s in sym_list], dtype=bool)

    ix34, pm34 = register_genes("GSE344995", ens34, sym34)
    sym27 = [ens_sym.get(e, "") for e in common27]
    ix27, pm27 = register_genes("GSE277810", common27, sym27)
    sym29 = [g29_sym_map.get(e.split(".")[0], PANEL_ENSEMBL_TO_SYM.get(e.split(".")[0], "")) for e in g29_order]
    ix29, pm29 = register_genes("GSE291638", g29_order, sym29)

    def run_and_store(gse, label, scale_desc, mat, idx_a, idx_b, grp_a, grp_b, gene_ixs, ens_list, sym_list, panel_mask, sens_mat=None, sens_label=""):
        nonlocal contrast_id
        contrast_id += 1
        res = welch_matrix_contrast(mat, idx_a, idx_b, panel_mask)
        sens = welch_matrix_contrast(sens_mat, idx_a, idx_b, panel_mask) if sens_mat is not None else None
        # Also compute Spearman concordance between primary and sensitivity differences where available
        sens_rho = np.nan
        if sens is not None:
            ok = np.isfinite(res["difference"]) & np.isfinite(sens["difference"])
            if ok.sum() > 10:
                sens_rho = float(spearmanr(res["difference"][ok], sens["difference"][ok]).statistic)

        contrast_rows.append({
            "contrast_id": contrast_id, "gse": gse, "contrast_label": label,
            "group_a": grp_a, "n_a": len(idx_a), "group_b": grp_b, "n_b": len(idx_b),
            "expression_scale": scale_desc, "m_full": res["m_full"], "m_panel": res["m_panel"],
            "zero_var_excluded": res["zero_var_excluded"],
            "n_sig_full_q05": int(np.nansum(res["q_full"] < 0.05)),
            "n_sig_panel_q05": int(np.nansum(res["q_panel"] < 0.05)),
            "sensitivity_method": sens_label, "sensitivity_spearman_rho": sens_rho,
        })

        for j in range(len(gene_ixs)):
            result_rows.append({
                "contrast_id": contrast_id, "gene_ix": int(gene_ixs[j]),
                "difference": res["difference"][j], "ci_low": res["ci_low"][j], "ci_high": res["ci_high"][j],
                "p_value": res["p_value"][j], "q_full": res["q_full"][j],
            })
            if panel_mask[j]:
                hrow = {
                    "contrast_id": contrast_id, "gse": gse, "contrast_label": label,
                    "gene": sym_list[j], "ensembl_id": ens_list[j],
                    "mean_a": res["mean_a"][j], "mean_b": res["mean_b"][j],
                    "difference": res["difference"][j], "ci_low": res["ci_low"][j], "ci_high": res["ci_high"][j],
                    "t_stat": res["t_stat"][j], "df": res["df"][j],
                    "p_value": res["p_value"][j], "q_full": res["q_full"][j],
                    "q_panel": res["q_panel"][j], "mw_p": res["mw_p"][j],
                    "m_full": res["m_full"], "m_panel": res["m_panel"],
                }
                if sens is not None:
                    hrow["sens_difference"] = sens["difference"][j]
                    hrow["sens_p_value"] = sens["p_value"][j]
                    hrow["sens_q_full"] = sens["q_full"][j]
                headline_rows.append(hrow)
        print(f"  Contrast {contrast_id:2d} [{gse}] {label}: n={len(idx_a)} vs {len(idx_b)} | m={res['m_full']} (panel={res['m_panel']}) | sig_full={int(np.nansum(res['q_full']<0.05))} | sig_panel={int(np.nansum(res['q_panel']<0.05))}")

    # --- GSE344995 contrasts (1-6) ---
    g34 = np.array([r["group"] for r in meta34])
    d34 = np.array([r["donor_line"] for r in meta34])
    run_and_store("GSE344995", "AATD_DMSO vs Ctrl_DMSO", "deposited log2 normalized", mat34,
                  np.where(g34 == "AATD_DMSO")[0], np.where(g34 == "Ctrl_DMSO")[0], "AATD_DMSO", "Ctrl_DMSO",
                  ix34, ens34, sym34, pm34)
    run_and_store("GSE344995", "AATD_SAHA vs AATD_DMSO", "deposited log2 normalized", mat34,
                  np.where(g34 == "AATD_SAHA")[0], np.where(g34 == "AATD_DMSO")[0], "AATD_SAHA", "AATD_DMSO",
                  ix34, ens34, sym34, pm34)
    run_and_store("GSE344995", "AATD_CBZ vs AATD_DMSO", "deposited log2 normalized", mat34,
                  np.where(g34 == "AATD_CBZ")[0], np.where(g34 == "AATD_DMSO")[0], "AATD_CBZ", "AATD_DMSO",
                  ix34, ens34, sym34, pm34)
    run_and_store("GSE344995", "AATD_SAHA vs AATD_CBZ", "deposited log2 normalized", mat34,
                  np.where(g34 == "AATD_SAHA")[0], np.where(g34 == "AATD_CBZ")[0], "AATD_SAHA", "AATD_CBZ",
                  ix34, ens34, sym34, pm34)
    # Donor-stratified sensitivity checks (UKA6 vs UKA4 for SAHA vs DMSO)
    run_and_store("GSE344995", "UKA6_SAHA vs UKA6_DMSO (donor sensitivity)", "deposited log2 normalized", mat34,
                  np.where((d34 == "UKA6") & (g34 == "AATD_SAHA"))[0], np.where((d34 == "UKA6") & (g34 == "AATD_DMSO"))[0],
                  "UKA6_SAHA", "UKA6_DMSO", ix34, ens34, sym34, pm34)
    run_and_store("GSE344995", "UKA4_SAHA vs UKA4_DMSO (donor sensitivity)", "deposited log2 normalized", mat34,
                  np.where((d34 == "UKA4") & (g34 == "AATD_SAHA"))[0], np.where((d34 == "UKA4") & (g34 == "AATD_DMSO"))[0],
                  "UKA4_SAHA", "UKA4_DMSO", ix34, ens34, sym34, pm34)

    # --- GSE277810 contrasts (7-12) ---
    g27 = np.array(grps27)
    mat27_log_no1 = np.log2(mat27_lin.to_numpy(dtype=float) + 0.1)  # pseudocount sensitivity
    for lbl, ga, gb in [
        ("WT_IL6_24h vs WT_0h", "WT::HepG2_24h_IL6", "WT::HepG2_0h"),
        ("WT_IL6_4h vs WT_0h", "WT::HepG2_4h_IL6", "WT::HepG2_0h"),
        ("WT_Peroxide_4h vs WT_0h", "WT::HepG2_4h_Peroxide", "WT::HepG2_0h"),
        ("WT_EtOH_24h vs WT_0h", "WT::HepG2_24h_EtOH", "WT::HepG2_0h"),
        ("APAmut_0h vs WT_0h", "APAmut::HepG2_0h", "WT::HepG2_0h"),
        ("APAmut_IL6_24h vs APAmut_0h", "APAmut::HepG2_24h_IL6", "APAmut::HepG2_0h"),
    ]:
        run_and_store("GSE277810", lbl, "log2(normalized_CPM + 1)", mat27_log,
                      np.where(g27 == ga)[0], np.where(g27 == gb)[0], ga, gb,
                      ix27, common27, sym27, pm27,
                      sens_mat=mat27_log_no1, sens_label="log2(normalized_CPM + 0.1) pseudocount sensitivity")

    # --- GSE291638 contrast (13): exact upstream DESeq2 median-of-ratios (no GM=1 rescaling) + unnormalized sensitivity ---
    g29 = np.array([r["group"] for r in meta29])
    run_and_store("GSE291638", "AATD_ZZ vs Healthy_MM", f"log2(DESeq2_SF_norm + 1); n_pos={npos29}; GM_SF={np.exp(np.mean(np.log(sf29))):.4f}",
                  mat29_norm, np.where(g29 == "AATD_ZZ")[0], np.where(g29 == "Healthy_MM")[0], "AATD_ZZ", "Healthy_MM",
                  ix29, g29_order, sym29, pm29,
                  sens_mat=mat29_unnorm, sens_label="unnormalized log2(raw_count + 1) sensitivity")

    # Donor concordance across UKA6 vs UKA4 SAHA response
    df_r = pd.DataFrame(result_rows)
    r5 = df_r[df_r.contrast_id == 5].set_index("gene_ix")["difference"]
    r6 = df_r[df_r.contrast_id == 6].set_index("gene_ix")["difference"]
    ok_d = r5.notna() & r6.notna()
    donor_rho = float(spearmanr(r5[ok_d], r6[ok_d]).statistic)
    print(f"  GSE344995 UKA6 vs UKA4 SAHA genome-wide Spearman rho = {donor_rho:.4f} (n={int(ok_d.sum())})")
    # Store donor rho on contrast 2
    contrast_rows[1]["sensitivity_method"] = "UKA6 vs UKA4 patient-line SAHA concordance"
    contrast_rows[1]["sensitivity_spearman_rho"] = donor_rho

    return sample_rows, contrast_rows, gene_rows, headline_rows, df_r


def audit_gse337858_methylation():
    """Stream GSE337858_Robertson_processed_data.txt.gz (204 EPIC arrays, 88 patients) and GPL21145 annotations."""
    sm33 = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE337nnn/GSE337858/matrix/GSE337858_series_matrix.txt.gz", "geo/GSE337858_series_matrix.txt.gz")
    gpl_path = fetch("https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL21nnn/GPL21145/suppl/GPL21145_MethylationEPIC_15073387_v-1-0.csv.gz", "geo/GPL21145_MethylationEPIC_15073387_v-1-0.csv.gz")
    proc_path = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE337nnn/GSE337858/suppl/GSE337858_Robertson_processed_data.txt.gz", "geo/GSE337858_Robertson_processed_data.txt.gz")

    m33 = parse_series_matrix_meta(sm33)
    gsms = m33["!Sample_geo_accession"][0]
    titles = m33["!Sample_title"][0]
    chars = m33["!Sample_characteristics_ch1"]
    smeta = []
    for i, gsm in enumerate(gsms):
        ch = {c[i].split(": ", 1)[0].lower(): c[i].split(": ", 1)[1] for c in chars if ": " in c[i]}
        smeta.append({
            "gse": "GSE337858", "gsm": gsm, "sample_label": titles[i],
            "tissue_char": ch.get("tissue", ""), "timepoint": ch.get("timepoint", ""),
            "source": ch.get("source", ""), "genotype": ch.get("genotype", ""),
            "patient": ch.get("patient", ""),
            "is_rerun": titles[i].endswith("_rerun"),
            "group": f"{ch.get('tissue', '')}_{ch.get('timepoint', '')}",
        })
    smeta_df = pd.DataFrame(smeta)
    title_to_meta = {r["sample_label"]: r for r in smeta}

    # Parse GPL21145 manifest for gene/coordinate annotations (keep panel+ZFP57 + compact lookup for top genome-wide hits)
    cpg_info = {}
    panel_cpgs = {}
    with gzip.open(gpl_path, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith("IlmnID,"):
                hdr = line.strip().split(",")
                break
        i_id = hdr.index("IlmnID")
        i_chr = hdr.index("CHR")
        i_pos = hdr.index("MAPINFO")
        i_gene = hdr.index("UCSC_RefGene_Name")
        i_grp = hdr.index("UCSC_RefGene_Group")
        i_rel = hdr.index("Relation_to_UCSC_CpG_Island")
        for line in fh:
            if line.startswith("[Controls]"):
                break
            parts = line.rstrip("\n").split(",")
            if len(parts) <= max(i_gene, i_rel):
                continue
            cid = parts[i_id]
            genes_here = sorted({g.strip() for g in parts[i_gene].split(";") if g.strip()})
            # Normalize upstream GPL21145 manifest typo '5URT' -> '5UTR' at source
            grp_first = parts[i_grp].split(";")[0].replace("5URT", "5UTR") if parts[i_grp] else ""
            cpg_info[cid] = (parts[i_chr], parts[i_pos], ";".join(genes_here), grp_first, parts[i_rel])
            hit = [g for g in genes_here if g in METH_PANEL_SET]
            if hit:
                panel_cpgs[cid] = hit

    print(f"GSE337858: loaded {len(cpg_info)} GPL21145 probes ({len(panel_cpgs)} mapped to 24-gene panel + ZFP57). Streaming matrix...", flush=True)

    # Stream processed matrix once using numpy for speed
    with gzip.open(proc_path, "rt", errors="replace") as fh:
        hdr_cols = [c.strip().strip('"') for c in fh.readline().rstrip("\n").split("\t")]
        n_samp = len(hdr_cols) // 2
        beta_cols = [hdr_cols[2 * i] for i in range(n_samp)]
        pval_cols = [hdr_cols[2 * i + 1] for i in range(n_samp)]
        assert all(p == b + "_Detection_Pval" for b, p in zip(beta_cols, pval_cols))
        col_idx = {name: i for i, name in enumerate(beta_cols)}

        # Identify exact index pairs:
        # 1) Technical reruns (2 pairs)
        rerun_pairs = [
            ("63.2013.059_y1", col_idx["63.2013.059_y1_cfDNA"], col_idx["63.2013.059_y1_cfDNA_rerun"]),
            ("63.2013.076_y3", col_idx["63.2013.076_y3_cfDNA"], col_idx["63.2013.076_y3_cfDNA_rerun"]),
        ]
        # 2) Same-(patient, Followup) paired liver tissue vs plasma cfDNA (excluding _rerun -> 38 pairs)
        non_rerun = smeta_df[~smeta_df.is_rerun]
        t_foll = non_rerun[non_rerun.tissue_char == "tissue"].set_index("patient")["sample_label"].to_dict()
        c_foll = non_rerun[(non_rerun.tissue_char == "cfDNA") & (non_rerun.timepoint == "Followup")].set_index("patient")["sample_label"].to_dict()
        c_base = non_rerun[(non_rerun.tissue_char == "cfDNA") & (non_rerun.timepoint == "Baseline")].set_index("patient")["sample_label"].to_dict()

        tc_patients = sorted(set(t_foll) & set(c_foll))
        tc_t_idx = np.array([col_idx[t_foll[p]] for p in tc_patients], dtype=int)
        tc_c_idx = np.array([col_idx[c_foll[p]] for p in tc_patients], dtype=int)

        long_patients = sorted(set(c_base) & set(c_foll))
        lg_b_idx = np.array([col_idx[c_base[p]] for p in long_patients], dtype=int)
        lg_f_idx = np.array([col_idx[c_foll[p]] for p in long_patients], dtype=int)

        print(f"  Paired tissue-vs-cfDNA (y3): n={len(tc_patients)} | Paired longitudinal cfDNA (Followup vs Baseline): n={len(long_patients)}", flush=True)

        # Accumulators across all CpGs
        fail_01 = np.zeros(n_samp, dtype=np.int64)
        fail_05 = np.zeros(n_samp, dtype=np.int64)
        valid_cnt = np.zeros(n_samp, dtype=np.int64)
        beta_sum = np.zeros(n_samp, dtype=np.float64)
        rerun_abs_sum = np.zeros(len(rerun_pairs), dtype=np.float64)
        rerun_cnt = np.zeros(len(rerun_pairs), dtype=np.int64)
        rerun_x_sum = np.zeros(len(rerun_pairs), dtype=np.float64)
        rerun_y_sum = np.zeros(len(rerun_pairs), dtype=np.float64)
        rerun_xx = np.zeros(len(rerun_pairs), dtype=np.float64)
        rerun_yy = np.zeros(len(rerun_pairs), dtype=np.float64)
        rerun_xy = np.zeros(len(rerun_pairs), dtype=np.float64)

        # Paired tissue-cfDNA per-patient Pearson accumulators across all CpGs
        n_tc = len(tc_patients)
        tc_n = np.zeros(n_tc, dtype=np.int64)
        tc_sx = np.zeros(n_tc, dtype=np.float64)
        tc_sy = np.zeros(n_tc, dtype=np.float64)
        tc_sxx = np.zeros(n_tc, dtype=np.float64)
        tc_syy = np.zeros(n_tc, dtype=np.float64)
        tc_sxy = np.zeros(n_tc, dtype=np.float64)
        tc_abs = np.zeros(n_tc, dtype=np.float64)

        # Store per-CpG paired stats cleanly in pre-allocated arrays (max ~900k probes)
        cpg_ids = []
        tc_mean_t = []
        tc_mean_c = []
        tc_diff = []
        tc_ci_lo = []
        tc_ci_hi = []
        tc_p = []
        tc_n_valid = []
        tc_det_pass_t = []
        tc_det_pass_c = []
        tc_r = []

        lg_mean_f = []
        lg_mean_b = []
        lg_diff = []
        lg_ci_lo = []
        lg_ci_hi = []
        lg_p = []
        lg_n_valid = []
        lg_det_pass = []

        CHUNK = 4000
        buf_ids = []
        buf_vals = []

        def process_chunk(ids_c, arr):
            # arr shape (K, 2*n_samp)
            betas = arr[:, 0::2]
            pvals = arr[:, 1::2]
            fin = np.isfinite(betas) & np.isfinite(pvals)
            valid_cnt[:] += fin.sum(axis=0)
            fail_01[:] += (fin & (pvals > 0.01)).sum(axis=0)
            fail_05[:] += (fin & (pvals > 0.05)).sum(axis=0)
            beta_sum[:] += np.where(fin, betas, 0.0).sum(axis=0)

            for ri, (_, ia, ib) in enumerate(rerun_pairs):
                ok = fin[:, ia] & fin[:, ib] & (pvals[:, ia] <= 0.01) & (pvals[:, ib] <= 0.01)
                if np.any(ok):
                    x, y = betas[ok, ia], betas[ok, ib]
                    rerun_cnt[ri] += len(x)
                    rerun_abs_sum[ri] += float(np.abs(x - y).sum())
                    rerun_x_sum[ri] += float(x.sum())
                    rerun_y_sum[ri] += float(y.sum())
                    rerun_xx[ri] += float((x * x).sum())
                    rerun_yy[ri] += float((y * y).sum())
                    rerun_xy[ri] += float((x * y).sum())

            # Tissue vs cfDNA (38 pairs): use QC-passing beta values (Detection_Pval <= 0.01 on BOTH)
            bt = betas[:, tc_t_idx]
            bc = betas[:, tc_c_idx]
            pt = pvals[:, tc_t_idx]
            pc = pvals[:, tc_c_idx]
            ok_tc = np.isfinite(bt) & np.isfinite(bc) & (pt <= 0.01) & (pc <= 0.01)
            tc_n[:] += ok_tc.sum(axis=0)
            tc_sx[:] += np.where(ok_tc, bt, 0.0).sum(axis=0)
            tc_sy[:] += np.where(ok_tc, bc, 0.0).sum(axis=0)
            tc_sxx[:] += np.where(ok_tc, bt * bt, 0.0).sum(axis=0)
            tc_syy[:] += np.where(ok_tc, bc * bc, 0.0).sum(axis=0)
            tc_sxy[:] += np.where(ok_tc, bt * bc, 0.0).sum(axis=0)
            tc_abs[:] += np.where(ok_tc, np.abs(bt - bc), 0.0).sum(axis=0)

            # Vectorized paired t-test per CpG (Tissue minus cfDNA)
            n_ok = ok_tc.sum(axis=1)
            d_mat = np.where(ok_tc, bt - bc, np.nan)
            mt = np.where(n_ok >= 3, np.nanmean(np.where(ok_tc, bt, np.nan), axis=1), np.nan)
            mc = np.where(n_ok >= 3, np.nanmean(np.where(ok_tc, bc, np.nan), axis=1), np.nan)
            md = np.where(n_ok >= 3, np.nanmean(d_mat, axis=1), np.nan)
            sd = np.where(n_ok >= 3, np.nanstd(d_mat, axis=1, ddof=1), np.nan)
            se = np.where((n_ok >= 3) & (sd > 0), sd / np.sqrt(np.maximum(n_ok, 1)), np.nan)
            tval = np.where(np.isfinite(se), md / se, np.nan)
            df_t = np.maximum(n_ok - 1, 1)
            pv = np.where(np.isfinite(tval), 2.0 * student_t.sf(np.abs(tval), df_t), np.nan)
            tcr = np.where(np.isfinite(tval), student_t.ppf(0.975, df_t), np.nan)
            lo = np.where(np.isfinite(tval), md - tcr * se, np.nan)
            hi = np.where(np.isfinite(tval), md + tcr * se, np.nan)

            # Per-CpG cross-patient Pearson r between paired liver tissue and cfDNA
            bt0 = np.where(ok_tc, bt - mt[:, None], 0.0)
            bc0 = np.where(ok_tc, bc - mc[:, None], 0.0)
            denom = np.sqrt((bt0 * bt0).sum(axis=1) * (bc0 * bc0).sum(axis=1))
            r_tc = np.where((n_ok >= 5) & (denom > 0), (bt0 * bc0).sum(axis=1) / np.where(denom > 0, denom, 1.0), np.nan)

            cpg_ids.extend(ids_c)
            tc_mean_t.append(mt)
            tc_mean_c.append(mc)
            tc_diff.append(md)
            tc_ci_lo.append(lo)
            tc_ci_hi.append(hi)
            tc_p.append(pv)
            tc_n_valid.append(n_ok)
            tc_det_pass_t.append((np.isfinite(pt) & (pt <= 0.01)).mean(axis=1))
            tc_det_pass_c.append((np.isfinite(pc) & (pc <= 0.01)).mean(axis=1))
            tc_r.append(r_tc)

            # Longitudinal Followup minus Baseline plasma cfDNA (74 paired patients, Detection_Pval <= 0.01 on both)
            bf = betas[:, lg_f_idx]
            bb = betas[:, lg_b_idx]
            pf = pvals[:, lg_f_idx]
            pb = pvals[:, lg_b_idx]
            ok_lg = np.isfinite(bf) & np.isfinite(bb) & (pf <= 0.01) & (pb <= 0.01)
            nl = ok_lg.sum(axis=1)
            dl_mat = np.where(ok_lg, bf - bb, np.nan)
            mf = np.where(nl >= 3, np.nanmean(np.where(ok_lg, bf, np.nan), axis=1), np.nan)
            mb = np.where(nl >= 3, np.nanmean(np.where(ok_lg, bb, np.nan), axis=1), np.nan)
            mdl = np.where(nl >= 3, np.nanmean(dl_mat, axis=1), np.nan)
            sdl = np.where(nl >= 3, np.nanstd(dl_mat, axis=1, ddof=1), np.nan)
            sel = np.where((nl >= 3) & (sdl > 0), sdl / np.sqrt(np.maximum(nl, 1)), np.nan)
            tvl = np.where(np.isfinite(sel), mdl / sel, np.nan)
            dfl = np.maximum(nl - 1, 1)
            pvl = np.where(np.isfinite(tvl), 2.0 * student_t.sf(np.abs(tvl), dfl), np.nan)
            tcrl = np.where(np.isfinite(tvl), student_t.ppf(0.975, dfl), np.nan)
            lol = np.where(np.isfinite(tvl), mdl - tcrl * sel, np.nan)
            hil = np.where(np.isfinite(tvl), mdl + tcrl * sel, np.nan)

            lg_mean_f.append(mf)
            lg_mean_b.append(mb)
            lg_diff.append(mdl)
            lg_ci_lo.append(lol)
            lg_ci_hi.append(hil)
            lg_p.append(pvl)
            lg_n_valid.append(nl)
            lg_det_pass.append(ok_lg.mean(axis=1))

        for line in fh:
            parts = line.rstrip("\n").split("\t")
            buf_ids.append(parts[0].strip('"'))
            buf_vals.append([np.nan if (x == "" or x == "NA") else float(x) for x in parts[1:]])
            if len(buf_ids) >= CHUNK:
                process_chunk(buf_ids, np.asarray(buf_vals, dtype=np.float64))
                buf_ids.clear()
                buf_vals.clear()
        if buf_ids:
            process_chunk(buf_ids, np.asarray(buf_vals, dtype=np.float64))

    n_cpg = len(cpg_ids)
    tc_mt = np.concatenate(tc_mean_t)
    tc_mc = np.concatenate(tc_mean_c)
    tc_d = np.concatenate(tc_diff)
    tc_lo = np.concatenate(tc_ci_lo)
    tc_hi = np.concatenate(tc_ci_hi)
    tc_pv = np.concatenate(tc_p)
    tc_nv = np.concatenate(tc_n_valid)
    tc_dpt = np.concatenate(tc_det_pass_t)
    tc_dpc = np.concatenate(tc_det_pass_c)
    tc_rv = np.concatenate(tc_r)

    lg_mf = np.concatenate(lg_mean_f)
    lg_mb = np.concatenate(lg_mean_b)
    lg_d = np.concatenate(lg_diff)
    lg_lo = np.concatenate(lg_ci_lo)
    lg_hi = np.concatenate(lg_ci_hi)
    lg_pv = np.concatenate(lg_p)
    lg_nv = np.concatenate(lg_n_valid)
    lg_dp = np.concatenate(lg_det_pass)

    # Full-matrix BH q across ALL finite CpGs & panel-level BH q across panel+ZFP57 CpGs
    panel_mask = np.array([cid in panel_cpgs for cid in cpg_ids], dtype=bool)
    tc_qf = np.full(n_cpg, np.nan)
    ok_tc_p = np.isfinite(tc_pv)
    tc_qf[ok_tc_p] = false_discovery_control(tc_pv[ok_tc_p])
    tc_qp = np.full(n_cpg, np.nan)
    ok_tc_pp = ok_tc_p & panel_mask
    tc_qp[ok_tc_pp] = false_discovery_control(tc_pv[ok_tc_pp])

    lg_qf = np.full(n_cpg, np.nan)
    ok_lg_p = np.isfinite(lg_pv)
    lg_qf[ok_lg_p] = false_discovery_control(lg_pv[ok_lg_p])
    lg_qp = np.full(n_cpg, np.nan)
    ok_lg_pp = ok_lg_p & panel_mask
    lg_qp[ok_lg_pp] = false_discovery_control(lg_pv[ok_lg_pp])

    print(f"GSE337858 streamed {n_cpg} EPIC CpGs! Tissue-vs-cfDNA sig (q<0.05): {int(np.nansum(tc_qf < 0.05))}/{int(ok_tc_p.sum())} | Longitudinal cfDNA sig (q<0.05): {int(np.nansum(lg_qf < 0.05))}/{int(ok_lg_p.sum())}", flush=True)

    # Build compact methylation summary CSV
    meth_rows = []
    # 1. Per-sample QC rows (204)
    sample_fail01_pct = 100.0 * fail_01 / np.maximum(valid_cnt, 1)
    sample_fail05_pct = 100.0 * fail_05 / np.maximum(valid_cnt, 1)
    sample_mean_beta = beta_sum / np.maximum(valid_cnt, 1)
    for i, lbl in enumerate(beta_cols):
        info = title_to_meta[lbl]
        meth_rows.append({
            "record": "sample_qc", "cpg": "", "gene": "", "chr": "", "pos": "", "feature_group": "", "cpg_island_rel": "",
            "sample_label": lbl, "gsm": info["gsm"], "patient": info["patient"],
            "tissue": info["tissue_char"], "timepoint": info["timepoint"], "is_rerun": info["is_rerun"],
            "n_probes_valid": int(valid_cnt[i]), "det_fail_p01_pct": float(sample_fail01_pct[i]),
            "det_fail_p05_pct": float(sample_fail05_pct[i]), "mean_beta": float(sample_mean_beta[i]),
        })

    # Attach sample QC to GSE337858 sample_rows
    g33_samples = []
    for i, lbl in enumerate(beta_cols):
        info = dict(title_to_meta[lbl])
        info["det_fail_p01_pct"] = float(sample_fail01_pct[i])
        info["mean_beta"] = float(sample_mean_beta[i])
        info["note"] = "Technical rerun duplicate" if info["is_rerun"] else "Unique patient-tissue-timepoint EPIC profile"
        g33_samples.append(info)

    # 2. Cohort-level QC & technical-rerun & paired patient concordance summaries
    is_t = np.array([title_to_meta[b]["tissue_char"] == "tissue" for b in beta_cols])
    is_c = np.array([title_to_meta[b]["tissue_char"] == "cfDNA" for b in beta_cols])
    u_qc = mannwhitneyu(sample_fail01_pct[is_c], sample_fail01_pct[is_t], alternative="two-sided")
    meth_rows.append({
        "record": "cohort_qc_summary", "sample_label": "cfDNA_vs_liver_tissue_det_fail_p01",
        "mean_a": float(np.mean(sample_fail01_pct[is_c])), "median_a": float(np.median(sample_fail01_pct[is_c])),
        "mean_b": float(np.mean(sample_fail01_pct[is_t])), "median_b": float(np.median(sample_fail01_pct[is_t])),
        "n_a": int(is_c.sum()), "n_b": int(is_t.sum()), "p_value": float(u_qc.pvalue),
        "n_probes_valid": n_cpg,
    })
    u_qc05 = mannwhitneyu(sample_fail05_pct[is_c], sample_fail05_pct[is_t], alternative="two-sided")
    meth_rows.append({
        "record": "cohort_qc_summary", "sample_label": "cfDNA_vs_liver_tissue_det_fail_p05",
        "mean_a": float(np.mean(sample_fail05_pct[is_c])), "median_a": float(np.median(sample_fail05_pct[is_c])),
        "mean_b": float(np.mean(sample_fail05_pct[is_t])), "median_b": float(np.median(sample_fail05_pct[is_t])),
        "n_a": int(is_c.sum()), "n_b": int(is_t.sum()), "p_value": float(u_qc05.pvalue),
        "n_probes_valid": n_cpg,
    })

    for ri, (plbl, ia, ib) in enumerate(rerun_pairs):
        n = rerun_cnt[ri]
        num = n * rerun_xy[ri] - rerun_x_sum[ri] * rerun_y_sum[ri]
        den = np.sqrt((n * rerun_xx[ri] - rerun_x_sum[ri] ** 2) * (n * rerun_yy[ri] - rerun_y_sum[ri] ** 2))
        pr = float(num / den) if den > 0 else np.nan
        meth_rows.append({
            "record": "technical_rerun", "sample_label": plbl,
            "n_probes_valid": int(n), "pearson_r": pr, "mean_abs_delta_beta": float(rerun_abs_sum[ri] / max(n, 1)),
        })

    # Per-patient paired liver tissue vs plasma cfDNA concordance (38 patients)
    pt_rs = []
    pt_mads = []
    for k, pt in enumerate(tc_patients):
        n = tc_n[k]
        num = n * tc_sxy[k] - tc_sx[k] * tc_sy[k]
        den = np.sqrt((n * tc_sxx[k] - tc_sx[k] ** 2) * (n * tc_syy[k] - tc_sy[k] ** 2))
        pr = float(num / den) if den > 0 else np.nan
        mad = float(tc_abs[k] / max(n, 1))
        pt_rs.append(pr)
        pt_mads.append(mad)
        meth_rows.append({
            "record": "paired_patient_concordance", "patient": pt, "sample_label": f"{pt}_y3_tissue_vs_cfDNA",
            "n_probes_valid": int(n), "pearson_r": pr, "mean_abs_delta_beta": mad,
        })

    meth_rows.append({
        "record": "cohort_qc_summary", "sample_label": "paired_tissue_vs_cfDNA_genomewide_summary",
        "n_a": len(tc_patients), "n_b": len(long_patients),
        "mean_a": float(np.nanmean(pt_rs)), "median_a": float(np.nanmedian(pt_rs)),
        "mean_b": float(np.nanmean(pt_mads)), "median_b": float(np.nanmedian(pt_mads)),
        "m_full": int(ok_tc_p.sum()), "m_panel": int(ok_tc_pp.sum()),
        "n_sig_full_q05": int(np.nansum(tc_qf < 0.05)), "n_sig_long_q05": int(np.nansum(lg_qf < 0.05)),
        "m_long_full": int(ok_lg_p.sum()), "m_long_panel": int(ok_lg_pp.sum()),
    })

    # 3. Export ALL panel+ZFP57 CpGs + top 200 genome-wide hits for both contrasts
    top_tc = set(np.argsort(np.where(np.isfinite(tc_pv), tc_pv, 1e9))[:200])
    top_lg = set(np.argsort(np.where(np.isfinite(lg_pv), lg_pv, 1e9))[:200])
    keep_idx = sorted(set(np.where(panel_mask)[0]) | top_tc | top_lg)
    for idx in keep_idx:
        cid = cpg_ids[idx]
        ch_s, pos_s, genes_s, grp_s, rel_s = cpg_info.get(cid, ("", "", "", "", ""))
        is_p = bool(panel_mask[idx])
        meth_rows.append({
            "record": "panel_cpg" if is_p else "top_genomewide_cpg",
            "cpg": cid, "gene": ";".join(panel_cpgs[cid]) if is_p else genes_s,
            "all_genes": genes_s, "chr": ch_s, "pos": pos_s, "feature_group": grp_s, "cpg_island_rel": rel_s,
            "tc_n_pairs": int(tc_nv[idx]), "tc_mean_tissue": float(tc_mt[idx]), "tc_mean_cfdna": float(tc_mc[idx]),
            "tc_diff_tissue_minus_cfdna": float(tc_d[idx]), "tc_ci_low": float(tc_lo[idx]), "tc_ci_high": float(tc_hi[idx]),
            "tc_p_value": float(tc_pv[idx]), "tc_q_epic": float(tc_qf[idx]), "tc_q_panel": float(tc_qp[idx]),
            "tc_det_pass_tissue": float(tc_dpt[idx]), "tc_det_pass_cfdna": float(tc_dpc[idx]),
            "tc_cross_patient_r": float(tc_rv[idx]),
            "lg_n_pairs": int(lg_nv[idx]), "lg_mean_followup": float(lg_mf[idx]), "lg_mean_baseline": float(lg_mb[idx]),
            "lg_diff_followup_minus_baseline": float(lg_d[idx]), "lg_ci_low": float(lg_lo[idx]), "lg_ci_high": float(lg_hi[idx]),
            "lg_p_value": float(lg_pv[idx]), "lg_q_epic": float(lg_qf[idx]), "lg_q_panel": float(lg_qp[idx]),
            "lg_det_pass_both": float(lg_dp[idx]),
            "m_full": int(ok_tc_p.sum()), "m_panel": int(ok_tc_pp.sum()),
            "m_long_full": int(ok_lg_p.sum()), "m_long_panel": int(ok_lg_pp.sum()),
        })

    n_panel_mapped = int(panel_mask.sum())
    n_panel_valid_r = int((panel_mask & np.isfinite(tc_rv)).sum())
    print(
        f"  cfDNA det_fail_p01 median={np.median(sample_fail01_pct[is_c]):.2f}% (mean={np.mean(sample_fail01_pct[is_c]):.2f}%) "
        f"vs liver tissue median={np.median(sample_fail01_pct[is_t]):.3f}% (mean={np.mean(sample_fail01_pct[is_t]):.2f}%, MW p={u_qc.pvalue:.3e})"
    )
    print(
        f"  cfDNA det_fail_p05 median={np.median(sample_fail05_pct[is_c]):.2f}% "
        f"vs liver tissue median={np.median(sample_fail05_pct[is_t]):.3f}% (MW p={u_qc05.pvalue:.3e}) | "
        f"panel+ZFP57 probes mapped in matrix={n_panel_mapped}, valid cross-patient r={n_panel_valid_r}"
    )
    print(f"  Paired {len(tc_patients)}-patient tissue-vs-cfDNA genome-wide Pearson r: median={np.nanmedian(pt_rs):.4f} (range {np.nanmin(pt_rs):.4f}-{np.nanmax(pt_rs):.4f}); mean |dbeta|={np.nanmean(pt_mads):.4f}")
    return g33_samples, pd.DataFrame(meth_rows)


def main():
    ot_rows = query_open_targets()
    cv_rows = query_clinvar_verified()
    pd.DataFrame(ot_rows + cv_rows).to_csv(ROOT / "serpina1_genetic_variants.csv", index=False, float_format="%.6g")

    sample_rows, contrast_rows, gene_rows, headline_rows, df_results = audit_rnaseq_cohorts()
    g33_samples, df_meth = audit_gse337858_methylation()

    pd.DataFrame(sample_rows + g33_samples).to_csv(ROOT / "geo_serpina1_samples.csv", index=False, float_format="%.6g")
    pd.DataFrame(contrast_rows).to_csv(ROOT / "geo_serpina1_contrasts.csv", index=False, float_format="%.6g")
    pd.DataFrame(gene_rows).to_csv(ROOT / "geo_serpina1_genes.csv", index=False)
    pd.DataFrame(headline_rows).to_csv(ROOT / "geo_serpina1_headline.csv", index=False, float_format="%.6g")
    df_results.to_csv(ROOT / "geo_serpina1_audit_results.csv", index=False, float_format="%.6g")
    df_meth.to_csv(ROOT / "geo_serpina1_methylation_summary.csv", index=False, float_format="%.6g")

    for fn in [
        "serpina1_genetic_variants.csv", "geo_serpina1_samples.csv", "geo_serpina1_contrasts.csv",
        "geo_serpina1_genes.csv", "geo_serpina1_headline.csv", "geo_serpina1_audit_results.csv",
        "geo_serpina1_methylation_summary.csv",
    ]:
        sz = (ROOT / fn).stat().st_size / (1024 * 1024)
        print(f"  Exported {fn}: {sz:.2f} MB")


if __name__ == "__main__":
    main()
