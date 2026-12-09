# Alpha-1 antitrypsin deficiency (`SERPINA1`) translational pharmacology

Passed internal AI review (2026-12-07).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24942720.svg)](https://doi.org/10.5281/zenodo.24942720)
[![Source and artifact checks](https://github.com/jmbailey-bio/SERPINA1/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/SERPINA1/actions/workflows/verify.yml)

This preprint integrates published clinical estimands in alpha-1 antitrypsin deficiency (AATD) with four primary public-data audits: direct target-level Open Targets 26.09 associations (zero pagination loss across all 24 pre-nominated Ensembl IDs) and UniProt-verified ClinVar alleles across 24 serpinopathy genes; four 2025–2026 human GEO multi-omic cohorts (`GSE344995` PiZZ iPSC-hepatocyte SAHA/CBZ RNA-seq, `GSE277810` HepG2 3’UTR polyadenylation stress RNA-seq, `GSE291638` neutrophil RNA-seq, and `GSE337858` paired liver tissue and plasma cfDNA Illumina EPIC methylation across 865,859 probes); biological-assembly 960-point SASA forensics across 12 human `SERPINA1` crystal structures (16 assembly/ablation evaluations including `PDB 9ZRW` BMN 349, `PDB 8PI2` intact and RCL-ablated apo controls, `PDB 9GGP`/`9HUD` Fab epitopes, and `PDB 3T1P` trimer ablation); and six stereodefined, alert-free single-site substitutions on BMN 349 (`A1C33`) at the sole passing polar ray `N14–H18` in this rigid-body screen. The six `SERPINA1-OPT` analogs are computational graph edits, not docked poses or assayed inhibitors. The OpenFDA probe on 7 December 2026 returned HTTP 429 (`OVER_RATE_LIMIT`, `Retry-After` 36,827 seconds), archived in `openfda_rate_limit_status.json`; this archive contains no FAERS report counts.

[Read the manuscript](SERPINA1_Translational_Pharmacology_Preprint.pdf) or [inspect its Markdown source](SERPINA1_Translational_Pharmacology_Preprint.md). Zenodo DOI: [10.5281/zenodo.24942720](https://doi.org/10.5281/zenodo.24942720). Code archive: [jmbailey-bio/SERPINA1](https://github.com/jmbailey-bio/SERPINA1).

## Reproduce the analyses

From this directory, use Python 3.12, `uv`, `curl`, and a local installation of Chrome or Chromium. Analysis scripts cache public primary responses under `.cache/`. Figures read the tracked CSV tables directly. Set `CHROME_BIN` if Chrome is not on the default path, and set `OPENFDA_API_KEY` if the unauthenticated OpenFDA quota is exhausted.

```sh
uv run --python 3.12 clinical_sources.py
uv run --python 3.12 geo_serpina1_genomics_audit.py
uv run --python 3.12 faers_serpina1_analysis.py --self-test
uv run --python 3.12 faers_serpina1_analysis.py
uv run --python 3.12 pdb_serpina1_structure_sasa.py
uv run --python 3.12 validate_serpina1_compounds_rdkit.py
uv run --python 3.12 make_serpina1_figures.py
uv run --python 3.12 build_pdf.py
```

Dependencies are declared in `pyproject.toml` (pinning `dimorphite-dl==2.1.0`; `uv.lock` is gitignored). `primary.py` is the shared atomic download helper. `faers_serpina1_analysis.py --self-test` verifies all 12 offline OpenFDA client branches.

## Analysis tables

| Files | Contents |
| --- | --- |
| [Literature](serpina1_primary_literature.csv) | PubMed identifiers, DOIs, exact publication/online dates (PubMed XML + Crossref backfill), and 15 verified ClinicalTrials.gov records for 25 primary papers |
| [Genetics](serpina1_genetic_variants.csv) · [Samples](geo_serpina1_samples.csv) · [Contrasts](geo_serpina1_contrasts.csv) · [Genes](geo_serpina1_genes.csv) · [Headline](geo_serpina1_headline.csv) · [Methylation](geo_serpina1_methylation_summary.csv) | Open Targets 26.09 direct target-level scores (`enableIndirect: false`, zero pagination loss), UniProt-verified ClinVar alleles (reconciling 24-aa signal peptide), sample provenance across 4 GEO cohorts, contrast denominators, panel summaries, and `GSE337858` EPIC QC + panel/top CpG results (`5URT` normalized to `5UTR`) |
| [Full RNA-seq results](geo_serpina1_audit_results.csv) | Full-matrix contrasts for `GSE344995`, `GSE277810`, and `GSE291638` indexed by `contrast_id` and `gene_ix` (11.69 MB, zero dropped genes) |
| [FAERS script](faers_serpina1_analysis.py) · [Rate-limit log](openfda_rate_limit_status.json) | 12-branch OpenFDA client, deduplication, AATD augmentation/vorinostat comparators, and live HTTP 429 snapshot |
| [Structure summary](serpina1_pdb_sasa_summary.csv) · [Atoms and rays](serpina1_pdb_atom_sasa.csv) · [Pocket residues](serpina1_pdb_pocket_residues.csv) | Biological-assembly 960- and 160-point SASA across 12 human `SERPINA1` PDB entries (16 evaluations including `8PI2_RCL_ablated`), apo-to-holo shifts, trimer ablation, and C–H/X–H exit-vector clearance |
| [Compounds](serpina1_compound_candidates.csv) | Canonical SMILES, RDKit descriptors, PAINS/Brenk alerts, `(1S,2R)` stereochemistry, and `dimorphite-dl` 2.1.0 pH 7.4 ionization states |
| [Figure 1](figures/figure1_associations.png) · [Figure 2](figures/figure2_omics.png) · [Figure 3](figures/figure3_structures.png) · [Figure 4](figures/figure4_chemistry.png) | Sequential 300-DPI publication figures rendered directly from tracked CSVs |

Blank inference cells indicate zero-variance or unestimable contrasts. Filter `serpina1_pdb_atom_sasa.csv` to `record=atom` before summing areas; rows marked `ray` are geometric clearance checks.

Jacob M. Bailey · Independent Researcher · ORCID 0009-0000-6433-5772
