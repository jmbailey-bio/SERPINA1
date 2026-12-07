"""Canonical RDKit descriptors for AATD clinical comparators, SERPINA1 crystal correctors, and six BMN 349 (A1C33) N14 substitutions."""
import json
from importlib.metadata import version

import gemmi
import numpy as np
import pandas as pd
from dimorphite_dl.protonate.detect import ProtonationSiteDetector
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

from primary import ROOT, fetch, table

CLINICAL = [
    ("vorinostat", "HDAC inhibitor / chaperone probe (GSE344995 SAHA)"),
    ("carbamazepine", "Autophagy inducer / AATD liver comparator (GSE344995 CBZ)"),
    ("alvelestat", "Clinical oral neutrophil elastase inhibitor (ASTRAEUS / ATALANTa)"),
    ("sivelestat", "Reference neutrophil elastase inhibitor comparator"),
]

CRYSTAL_LIGANDS = [
    ("A1C33", "9ZRW", "Co-crystallized BMN 349 Z-AAT polymerization blocker (parent)"),
    ("R7Z", "7AEL", "Co-crystallized GSK716 Z-AAT corrector"),
    ("UKZ", "7NPL", "Co-crystallized cmpd 11 Z-AAT corrector"),
    ("UL2", "7NPK", "Co-crystallized cmpd 3 benzoxazolone corrector"),
]

# Six polar N1-substituents preserving (1S,2R) chirality, MW < 500, 0 Lipinski flags, and 0 alerts
FRAGMENTS = [
    ("CCO", "2-hydroxyethyl"),
    ("CCOC", "2-methoxyethyl"),
    ("CC(=O)N", "2-amino-2-oxoethyl"),
    ("CC(=O)NC", "2-(methylamino)-2-oxoethyl"),
    ("CCNC(=O)C", "2-acetamidoethyl"),
    ("CC(=O)O", "carboxymethyl"),
]


def alerts(mol, name):
    params = FilterCatalogParams()
    params.AddCatalog(getattr(params.FilterCatalogs, name))
    return [hit.GetDescription() for hit in FilterCatalog(params).GetMatches(mol)]


def descriptors(name, smiles, source, **fields):
    raw = Chem.MolFromSmiles(smiles)
    if raw is None or len(Chem.GetMolFrags(raw)) != 1:
        raise ValueError(f"{name} SMILES is empty or disconnected")
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(raw))
    canon = Chem.MolToSmiles(mol)
    hydrogenated = Chem.AddHs(mol)
    charge = Chem.GetFormalCharge(mol)
    seen = set()
    sites = []
    for site in ProtonationSiteDetector()._detect_all_sites_in_molecule(hydrogenated):
        for pka in site.pkas:
            idx = site.idxs_match[pka.idx_site]
            if idx in seen:
                continue
            seen.add(idx)
            atom = mol.GetAtomWithIdx(idx)
            basic = atom.GetSymbol() == "N" and "*" not in site.name
            shift = (7.4 - pka.mean) if basic else (pka.mean - 7.4)
            fraction = 1.0 / (1.0 + 10.0 ** np.clip(shift, -300, 300))
            charge += (fraction if basic else -fraction) - atom.GetFormalCharge()
            sites.append({
                "atom": idx, "element": atom.GetSymbol(), "rule": site.name,
                "kind": "base" if basic else "acid", "class_mean_pKa": pka.mean,
                "fraction_ionized": fraction,
            })
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    pains, brenk = [alerts(mol, key) for key in ("PAINS", "BRENK")]
    mw = Descriptors.MolWt(mol)
    clogp = Crippen.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    lip_flags = int(mw > 500) + int(clogp > 5) + int(hbd > 5) + int(hba > 10)
    return {
        "compound": name, "source": source, "smiles": canon,
        "MW": mw, "cLogP": clogp,
        "TPSA": rdMolDescriptors.CalcTPSA(mol), "HBD": hbd,
        "HBA": hba, "rotatable_bonds": Lipinski.NumRotatableBonds(mol),
        "fraction_sp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "PAINS": len(pains), "Brenk": len(brenk), "alert_names": " | ".join(pains + brenk),
        "stereocenters": json.dumps(centers), "independent_sites": json.dumps(sites),
        "ionization_version": version("dimorphite-dl"), "mean_charge_pH74": charge,
        "lipinski_mw_over_500": bool(mw > 500),
        "lipinski_violations": lip_flags,
        **fields,
    }


def template(ccd, anchor, hydrogen):
    block = gemmi.cif.read(str(fetch(
        f"https://files.rcsb.org/ligands/download/{ccd}.cif", f"structures/{ccd}.cif"
    ))).sole_block()
    atoms = table(block, "_chem_comp_atom.")
    bonds = table(block, "_chem_comp_bond.")
    names = [atom["atom_id"] for atom in atoms]
    if not any({row["atom_id_1"], row["atom_id_2"]} == {anchor, hydrogen} for row in bonds):
        raise ValueError(f"{ccd} has no bond {anchor}-{hydrogen}")
    mol = Chem.RWMol()
    conf = Chem.Conformer(len(names))
    for i, atom in enumerate(atoms):
        rd_atom = Chem.Atom(atom["type_symbol"].capitalize())
        rd_atom.SetFormalCharge(int(atom["charge"]))
        rd_atom.SetProp("ccd_atom", atom["atom_id"])
        mol.AddAtom(rd_atom)
        conf.SetAtomPosition(i, [float(atom["pdbx_model_Cartn_" + axis + "_ideal"]) for axis in "xyz"])
    order = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE}
    for bond in bonds:
        mol.AddBond(names.index(bond["atom_id_1"]), names.index(bond["atom_id_2"]), order[bond["value_order"]])
    mol.AddConformer(conf)
    built = mol.GetMol()
    Chem.SanitizeMol(built)
    Chem.AssignAtomChiralTagsFromStructure(built)
    for i, atom in enumerate(atoms):
        if atom["pdbx_stereo_config"] not in ("R", "S"):
            built.GetAtomWithIdx(i).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    built = Chem.RemoveHs(built)
    anchor_idx = next(atom.GetIdx() for atom in built.GetAtoms() if atom.GetProp("ccd_atom") == anchor)
    return built, anchor_idx


def substitute(parent, anchor_idx, fragment):
    added = Chem.MolFromSmiles(fragment)
    if added is None:
        raise ValueError(fragment)
    edited = Chem.RWMol(Chem.CombineMols(parent, added))
    edited.AddBond(anchor_idx, parent.GetNumAtoms(), Chem.BondType.SINGLE)
    Chem.SanitizeMol(edited)
    return Chem.MolToSmiles(edited)


def main():
    rows = []
    for name, cat in CLINICAL:
        slug = name.replace(" ", "%20")
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{slug}/property/IsomericSMILES,SMILES/JSON"
        payload = json.loads(fetch(url, f"chemistry/{name.replace(' ', '_')}.json").read_text())
        prop = payload["PropertyTable"]["Properties"][0]
        smiles = prop.get("IsomericSMILES") or prop["SMILES"]
        rows.append(descriptors(
            name, smiles, f"https://pubchem.ncbi.nlm.nih.gov/compound/{prop['CID']}",
            category=cat, pdb="",
        ))

    for comp_id, pdb_id, cat in CRYSTAL_LIGANDS:
        comp = json.loads(fetch(
            f"https://data.rcsb.org/rest/v1/core/chemcomp/{comp_id}", f"structures/{comp_id}.json"
        ).read_text())
        desc_block = comp["rcsb_chem_comp_descriptor"]
        parent_smiles = desc_block.get("SMILES_stereo") or desc_block["SMILES"]
        rows.append(descriptors(
            comp_id, parent_smiles, f"https://data.rcsb.org/rest/v1/core/chemcomp/{comp_id}",
            category=cat, pdb=pdb_id,
        ))

    rays = pd.read_csv(ROOT / "serpina1_pdb_atom_sasa.csv")
    rays_9zrw = rays[
        (rays.record == "ray") & (rays.entry_key == "9ZRW_BMN349")
        & (rays.pass_clear == True) & (rays.bound_sasa_960 > 0)
    ].sort_values("minimum_clearance_A", ascending=False)
    if rays_9zrw.empty:
        raise ValueError("No passing solvent-exposed X-H ray on 9ZRW A1C33")

    parent_mol = host = chosen = None
    rejected_notes = []
    for _, candidate in rays_9zrw.iterrows():
        trial, trial_anchor = template("A1C33", str(candidate.atom), str(candidate.hydrogen))
        a_atom = trial.GetAtomWithIdx(trial_anchor)
        if a_atom.GetTotalNumHs() < 1:
            continue
        built = []
        fail_reason = ""
        for fragment, frag_label in FRAGMENTS:
            product = substitute(trial, trial_anchor, fragment)
            row = descriptors(
                f"SERPINA1-OPT-{len(built) + 1}", product,
                f"Single {candidate.ray_type} substitution of A1C33 (BMN 349) at {candidate.atom} (2-oxoindoline N1)",
                category="Computational substitution", pdb="9ZRW",
                parent_atom=str(candidate.atom), parent_hydrogen=str(candidate.hydrogen),
                parent_ray_type=str(candidate.ray_type),
                parent_min_clearance_A=float(candidate.minimum_clearance_A),
                parent_bound_sasa_960=float(candidate.bound_sasa_960),
                fragment=fragment, fragment_name=frag_label,
            )
            if row["PAINS"] or row["Brenk"]:
                fail_reason = f"alert:{row['alert_names']}"
                built = []
                break
            if "?" in row["stereocenters"]:
                fail_reason = f"unassigned_stereocenter:{row['stereocenters']}"
                built = []
                break
            if row["lipinski_violations"] > 0:
                fail_reason = f"lipinski:{row['lipinski_violations']}"
                built = []
                break
            mol = Chem.MolFromSmiles(row["smiles"])
            if not mol.HasSubstructMatch(trial, useChirality=True):
                fail_reason = "chiral_substructure_mismatch"
                built = []
                break
            built.append(row)
        if len(built) == len(FRAGMENTS):
            parent_mol, host, chosen = trial, candidate, built
            break
        rejected_notes.append((str(candidate.atom), str(candidate.hydrogen), float(candidate.minimum_clearance_A), fail_reason))

    if chosen is None:
        raise ValueError(f"No 9ZRW A1C33 ray produced six clean substitutions; rejected={rejected_notes}")

    print("Rejected wider rays (if any):", rejected_notes)
    print(f"Selected ray: A1C33 {host.atom}-{host.hydrogen} ({host.ray_type}, clearance {host.minimum_clearance_A:.3f} A, bound_sasa_960 {host.bound_sasa_960:.2f} A2)")

    parent_row = next(row for row in rows if row["compound"] == "A1C33")
    if Chem.MolToSmiles(parent_mol) != parent_row["smiles"]:
        parent_row = descriptors(
            "A1C33", Chem.MolToSmiles(parent_mol), parent_row["source"],
            category=parent_row["category"], pdb="9ZRW",
            parent_atom=str(host.atom), parent_hydrogen=str(host.hydrogen),
        )
        rows = [row if row["compound"] != "A1C33" else parent_row for row in rows]
    rows.extend(chosen)

    out = pd.DataFrame(rows)
    if out.smiles.duplicated().any():
        raise ValueError("Canonical SMILES are not unique")
    out.to_csv(ROOT / "serpina1_compound_candidates.csv", index=False, float_format="%.6g")
    print(out[["compound", "pdb", "MW", "cLogP", "TPSA", "HBD", "HBA", "PAINS", "Brenk", "mean_charge_pH74", "lipinski_violations", "alert_names"]].to_string(index=False))


if __name__ == "__main__":
    main()
