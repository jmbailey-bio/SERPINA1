"""Biological-assembly 960-point SASA forensics, apo-to-holo cryptic-pocket remodeling, and exit-vector screen for human SERPINA1 (P01009)."""
from collections import defaultdict
import json

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from primary import ROOT, fetch, table

RADII = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "SE": 1.90, "I": 1.98,
}
SIGNAL_PEPTIDE = 24

# Cryptic-pocket residues in UniProt P01009 numbering (mature = UniProt - 24)
CRYPTIC_POCKET_UNIPROT = {
    217: "K", 218: "W", 222: "F", 227: "T", 245: "M", 268: "Y", 276: "F",
    312: "L", 313: "P", 314: "K", 315: "L", 317: "I", 362: "L", 364: "I",
    366: "E", 390: "F", 394: "F", 396: "F", 398: "M", 412: "V",
}
# Key clinical/structural landmarks (mature + 24): F51L(75), G192C(216), C232S(256), E264V S(288), E342K Z(366), M351V(375), M358R/V P1(382)
AAT_LANDMARKS_UNIPROT = {75: "F", 216: "G", 256: "C", 288: "E", 366: "E", 375: "M", 382: "M"}

STRUCTURES = [
    # Group A: Cryptic-pocket small-molecule complexes (C232S AAT, monomeric assembly 1)
    {
        "entry_key": "9ZRW_BMN349", "pdb": "9ZRW", "group": "cryptic_pocket_holo",
        "partner": "A1C33", "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "M-AAT C232S (per RCSB entity sequence) + BMN 349 (A1C33; 1.87 A; released 2026-10-28; PMID 42065867); mature RCL 342-357 disordered",
    },
    {
        "entry_key": "7AEL_GSK716", "pdb": "7AEL", "group": "cryptic_pocket_holo",
        "partner": "R7Z", "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "C232S AAT + GSK716 (R7Z; 1.76 A; PMID 33512066); mature RCL 342-356 disordered",
    },
    {
        "entry_key": "7NPL_Cmpd11", "pdb": "7NPL", "group": "cryptic_pocket_holo",
        "partner": "UKZ", "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "C232S AAT + cmpd 11 (UKZ; 1.82 A; PMID 33753261); mature Glu342 resolved (3.15 A to UKZ), 343-356 disordered",
    },
    {
        "entry_key": "7NPK_Cmpd3", "pdb": "7NPK", "group": "cryptic_pocket_holo",
        "partner": "UL2", "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "C232S AAT + cmpd 3 (UL2; 1.83 A; PMID 33753261); mature 197-201 and 342-356 disordered",
    },
    # Group B: Apo native, stabilizing triple mutant, and pathogenic monomeric variants
    {
        "entry_key": "8PI2_Apo_C232S", "pdb": "8PI2", "group": "apo_and_variants",
        "partner": "none", "mode": "monomer_surface", "assembly": "1",
        "note": "Apo native M-AAT C232S (1.48 A; RCSB citation 'To be published'; 0 missing residues 24-394); intact apo baseline",
    },
    {
        "entry_key": "8PI2_RCL_ablated", "pdb": "8PI2", "group": "apo_and_variants",
        "partner": "none", "mode": "monomer_surface", "assembly": "1",
        "exclude_mature_range": (342, 357),
        "note": "RCL-ablated apo M-AAT C232S control (mature 342-357 removed to match missing RCL coordinates in 9ZRW/7AEL/7NPK)",
    },
    {
        "entry_key": "1QLP_WT_Native", "pdb": "1QLP", "group": "apo_and_variants",
        "partner": "none", "mode": "monomer_surface", "assembly": "1",
        "note": "Canonical intact wild-type M-AAT (2.00 A; 0 mutations; 0 missing residues 24-394; PMID 10933492)",
    },
    {
        "entry_key": "9VDI_TM_asm1", "pdb": "9VDI", "group": "apo_and_variants",
        "partner": "none", "mode": "monomer_surface", "assembly": "1",
        "note": "Recombinant F51L/M351V/M358V triple mutant asm1 (2.60 A; 2026-04-15; PMID 41475648); also carries A70G/R101H/E376D",
    },
    {
        "entry_key": "9VDI_TM_asm2", "pdb": "9VDI", "group": "apo_and_variants",
        "partner": "none", "mode": "monomer_surface", "assembly": "2",
        "note": "Recombinant triple mutant asm2 (chain B1) cross-assembly check",
    },
    {
        "entry_key": "5IO1_ZAAT_asm1", "pdb": "5IO1", "group": "apo_and_variants",
        "partner": "none", "mode": "monomer_surface", "assembly": "1",
        "note": "Z-AAT (E342K) monomer asm1 (3.34 A; PMID 27246852); engineered M358R/T345C; RCL 347-352 disordered",
    },
    {
        "entry_key": "8P4J_Sydney_G192C", "pdb": "8P4J", "group": "apo_and_variants",
        "partner": "none", "mode": "monomer_surface", "assembly": "1",
        "note": "Sydney G192C deficiency variant (1.91 A; PMID 38523412); breach loop 105-110 and RCL 344-351 disordered",
    },
    # Group C: Antibody Fab complexes on cleaved/polymer-like AAT
    {
        "entry_key": "9GGP_2C1_Fab", "pdb": "9GGP", "group": "fab_epitopes",
        "partner": "nonreceptor", "mode": "receptor_footprint", "assembly": "1",
        "note": "Cleaved AAT (chains A+B) + anti-polymer 2C1 Fab (1.84 A; 2025-05-14; PMID 40333971)",
    },
    {
        "entry_key": "9HUD_NonSel_Fab_asm1", "pdb": "9HUD", "group": "fab_epitopes",
        "partner": "nonreceptor", "mode": "receptor_footprint", "assembly": "1",
        "note": "Cleaved AAT (chains A+B) + conformationally nonselective Fab asm1 (2.42 A; 2025-11-26; PMID 41231946)",
    },
    {
        "entry_key": "9HUD_NonSel_Fab_asm2", "pdb": "9HUD", "group": "fab_epitopes",
        "partner": "nonreceptor", "mode": "receptor_footprint", "assembly": "2",
        "note": "Cleaved AAT (chains C+D) + nonselective Fab asm2 cross-assembly check",
    },
    # Group D: C-terminal domain-swapped polymer trimer & monomer ablation
    {
        "entry_key": "3T1P_Trimer_asm1", "pdb": "3T1P", "group": "polymer_trimer",
        "partner": "other_protomers", "mode": "protomer_interface", "assembly": "1",
        "note": "Domain-swapped AAT trimer asm1 (3.90 A; PMID 21909074; protomer A1 vs A2+A3; C232S/S292C/T339C/M358R)",
    },
    {
        "entry_key": "3T1P_Monomer_ablation", "pdb": "3T1P", "group": "polymer_trimer",
        "partner": "none", "mode": "monomer_surface", "assembly": "1", "restrict_chains": {"A1"},
        "note": "Monomer-ablated chain A1 of 3T1P (removes partner protomers A2+A3 to quantify domain-swap burial)",
    },
]


def sphere(n):
    k = np.arange(n)
    z = 1 - 2 * (k + 0.5) / n
    theta = k * np.pi * (3 - np.sqrt(5))
    radius = np.sqrt(np.maximum(0, 1 - z * z))
    return np.column_stack((radius * np.cos(theta), radius * np.sin(theta), z))


SPHERES = {160: sphere(160), 960: sphere(960)}


def load(pid):
    path = fetch(f"https://files.rcsb.org/download/{pid}.cif.gz", f"structures/{pid}.cif.gz")
    block = gemmi.cif.read(str(path)).sole_block()
    return block, gemmi.make_structure_from_block(block)


def meta(pid):
    return json.loads(fetch(f"https://data.rcsb.org/rest/v1/core/entry/{pid}", f"structures/{pid}.json").read_text())


def sequence(accession):
    data = json.loads(fetch(f"https://rest.uniprot.org/uniprotkb/{accession}.json", f"uniprot/{accession}.json").read_text())
    return data["sequence"]["value"]


def residue_map(block, accession):
    mapped = {}
    for row in table(block, "_struct_ref_seq."):
        if row.get("pdbx_db_accession") != accession:
            continue
        beg, end = int(row["seq_align_beg"]), int(row["seq_align_end"])
        db, db_end = int(row["db_align_beg"]), int(row["db_align_end"])
        if db_end - db != end - beg:
            raise ValueError((accession, row))
        strand = row["pdbx_strand_id"]
        for seq in range(beg, end + 1):
            mapped[(strand, seq)] = db + (seq - beg)
    if not mapped:
        raise ValueError(f"No _struct_ref_seq rows for {accession}")
    return mapped


def entity_map(model, strand_map):
    out = {}
    for chain in model:
        for res in chain:
            uni = strand_map.get((chain.name, res.label_seq))
            if uni is not None:
                out[(res.entity_id, res.label_seq)] = uni
    if not out:
        raise ValueError("Chain mapping did not transfer onto entity sequence numbers")
    return out


def chosen_atoms(res):
    weights = defaultdict(float)
    for atom in res:
        if atom.altloc != "\x00":
            weights[atom.altloc] += atom.occ
    alt = sorted(weights, key=lambda key: (-weights[key], key))[0] if weights else ""
    picked = []
    for atom in res:
        if atom.is_hydrogen() or atom.occ <= 0:
            continue
        if atom.altloc not in ("\x00", alt):
            continue
        element = atom.element.name.upper()
        if element not in RADII:
            continue
        picked.append(atom)
    return picked


def xyz(atom):
    return np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)


def areas(counts, radii, n_points):
    return 4.0 * np.pi * (radii ** 2) * counts / n_points


def sasa_single(target_xyz, target_r):
    t_tree = cKDTree(target_xyz)
    t_max = float(target_r.max())
    res = {}
    for n_points, points in SPHERES.items():
        free = np.empty(len(target_xyz), dtype=int)
        for i in range(len(target_xyz)):
            shell = target_xyz[i] + points * target_r[i]
            t_near = [j for j in t_tree.query_ball_point(target_xyz[i], target_r[i] + t_max) if j != i]
            free[i] = len(points) if not t_near else int((cdist(shell, target_xyz[t_near]) >= target_r[t_near]).all(1).sum())
        res[n_points] = areas(free, target_r, n_points)
    return res


def sasa_delta(target_xyz, target_r, other_xyz, other_r):
    both_xyz = np.vstack([target_xyz, other_xyz])
    both_r = np.concatenate([target_r, other_r])
    t_tree = cKDTree(target_xyz)
    b_tree = cKDTree(both_xyz)
    t_max = float(target_r.max())
    b_max = float(both_r.max())
    res = {}
    for n_points, points in SPHERES.items():
        free = np.empty(len(target_xyz), dtype=int)
        bound = np.empty(len(target_xyz), dtype=int)
        for i in range(len(target_xyz)):
            shell = target_xyz[i] + points * target_r[i]
            t_near = [j for j in t_tree.query_ball_point(target_xyz[i], target_r[i] + t_max) if j != i]
            b_near = [j for j in b_tree.query_ball_point(target_xyz[i], target_r[i] + b_max) if j != i]
            free[i] = len(points) if not t_near else int((cdist(shell, target_xyz[t_near]) >= target_r[t_near]).all(1).sum())
            bound[i] = len(points) if not b_near else int((cdist(shell, both_xyz[b_near]) >= both_r[b_near]).all(1).sum())
        fa = areas(free, target_r, n_points)
        ba = areas(bound, target_r, n_points)
        res[n_points] = (fa, ba, fa - ba)
    return res


def fit(x, y):
    u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    sign = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, sign]) @ vt


def ray_directions(comp, names, points):
    block = gemmi.cif.read(str(fetch(
        f"https://files.rcsb.org/ligands/download/{comp}.cif", f"structures/{comp}.cif"
    ))).sole_block()
    ideal = {
        row["atom_id"]: np.array([float(row["pdbx_model_Cartn_" + axis + "_ideal"]) for axis in "xyz"])
        for row in table(block, "_chem_comp_atom.")
    }
    graph = defaultdict(set)
    for row in table(block, "_chem_comp_bond."):
        a, b = row["atom_id_1"], row["atom_id_2"]
        graph[a].add(b)
        graph[b].add(a)
    observed = dict(zip(names, points))
    out = defaultdict(list)
    for atom in names:
        neighbors = sorted(graph[atom] & observed.keys())
        frame = [atom] + neighbors
        if len(frame) < 3 and neighbors:
            frame += sorted((graph[neighbors[0]] & observed.keys()) - set(frame))
        if len(frame) < 3:
            continue
        rotation = fit(np.array([ideal[k] for k in frame]), np.array([observed[k] for k in frame]))
        for hydrogen in sorted(graph[atom]):
            if hydrogen.startswith("H") and hydrogen in ideal:
                vector = (ideal[hydrogen] - ideal[atom]) @ rotation
                out[atom].append((hydrogen, vector / np.linalg.norm(vector)))
    return out


def extract_ca_and_sidechain(pid, asm_name, uni_ref="P01009"):
    """Extract CA and heavy-atom coordinates indexed by UniProt P01009 position for apo-to-holo pocket shift audit."""
    block, structure = load(pid)
    assembly = next(item for item in structure.assemblies if item.name == asm_name)
    model = gemmi.make_assembly(assembly, structure[0], gemmi.HowToNameCopiedChain.AddNumber)
    uni_of = entity_map(structure[0], residue_map(block, uni_ref))
    ca, heavy = {}, {}
    for ch in model:
        for res in ch:
            if res.entity_type != gemmi.EntityType.Polymer:
                continue
            u = uni_of.get((res.entity_id, res.label_seq))
            if u is None or u in ca:
                continue
            atoms = chosen_atoms(res)
            pts = {a.name: xyz(a) for a in atoms}
            if "CA" in pts:
                ca[u] = pts["CA"]
                heavy[u] = pts
    return ca, heavy


def compute_pocket_shifts(apo_pid="8PI2", holo_specs=("9ZRW", "7AEL", "7NPL", "7NPK")):
    """Rigid-core Kabsch alignment of apo 8PI2 (C232S) onto each holo complex to quantify cryptic-pocket induced-fit shifts."""
    apo_ca, apo_heavy = extract_ca_and_sidechain(apo_pid, "1")
    # Rigid serpin core anchors away from RCL and cryptic pocket (mature 50-185, 255-280 -> UniProt 74-209, 279-304)
    core_pos = list(range(74, 210)) + list(range(279, 305))
    shift_rows = []
    for hpid in holo_specs:
        h_ca, h_heavy = extract_ca_and_sidechain(hpid, "1")
        common = [p for p in core_pos if p in apo_ca and p in h_ca]
        X = np.stack([apo_ca[p] for p in common])
        Y = np.stack([h_ca[p] for p in common])
        xm, ym = X.mean(0), Y.mean(0)
        R = fit(X - xm, Y - ym)
        core_rmsd = float(np.sqrt((((X - xm) @ R - (Y - ym)) ** 2).sum(1).mean()))
        for u in sorted(CRYPTIC_POCKET_UNIPROT):
            if u not in apo_heavy or u not in h_heavy:
                continue
            shared_atoms = sorted(set(apo_heavy[u]) & set(h_heavy[u]))
            if not shared_atoms:
                continue
            xa = np.stack([apo_heavy[u][k] for k in shared_atoms])
            ya = np.stack([h_heavy[u][k] for k in shared_atoms])
            xa_al = (xa - xm) @ R + ym
            dists = np.linalg.norm(xa_al - ya, axis=1)
            ca_shift = float(np.linalg.norm(((apo_ca[u] - xm) @ R + ym) - h_ca[u]))
            max_idx = int(np.argmax(dists))
            shift_rows.append({
                "apo_pdb": apo_pid, "holo_pdb": hpid, "core_ca_rmsd_A": core_rmsd,
                "uniprot_position": u, "mature_position": u - SIGNAL_PEPTIDE,
                "ca_shift_A": ca_shift, "heavy_rmsd_A": float(np.sqrt((dists ** 2).mean())),
                "max_atom_shift_A": float(dists[max_idx]), "max_shift_atom": shared_atoms[max_idx],
            })
    return pd.DataFrame(shift_rows)


def collect(spec, ref_seq):
    pid = spec["pdb"]
    block, structure = load(pid)
    info = meta(pid)
    assembly = next(item for item in structure.assemblies if item.name == spec["assembly"])
    model = gemmi.make_assembly(assembly, structure[0], gemmi.HowToNameCopiedChain.AddNumber)
    strand_map = residue_map(block, "P01009")
    uni_of = entity_map(structure[0], strand_map)

    aa_map = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
        "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
        "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M",
    }
    mismatch_pos = set()
    for ch in structure[0]:
        for res in ch:
            u = uni_of.get((res.entity_id, res.label_seq))
            if u is not None and res.name in aa_map and ref_seq[u - 1] != aa_map[res.name]:
                mismatch_pos.add(f"{ref_seq[u - 1]}{u - SIGNAL_PEPTIDE}{aa_map[res.name]}")

    receptor_entities = {entity for (entity, _), _ in uni_of.items()}
    restrict = spec.get("restrict_chains")
    exclude_range = spec.get("exclude_mature_range")
    exclude_uniprot = (
        set(range(exclude_range[0] + SIGNAL_PEPTIDE, exclude_range[1] + SIGNAL_PEPTIDE + 1))
        if exclude_range is not None
        else set()
    )
    mode = spec["mode"]

    # Check crystal symmetry-mate contacts for ligand_burial entries
    sym_contacts = 0
    if mode == "ligand_burial":
        ns = gemmi.NeighborSearch(structure[0], structure.cell, 4.5).populate()
        sym_set = set()
        for ch in structure[0]:
            for res in ch:
                if res.name == spec["partner"]:
                    for a in chosen_atoms(res):
                        for mark in ns.find_atoms(a.pos, "\0", radius=4.5):
                            if mark.image_idx != 0:
                                cra = mark.to_cra(structure[0])
                                if cra.residue.entity_type == gemmi.EntityType.Polymer:
                                    sym_set.add((mark.image_idx, cra.chain.name, str(cra.residue.seqid)))
        sym_contacts = len(sym_set)

    receptor, partner = [], []
    for chain in model:
        if restrict is not None and chain.name not in restrict:
            continue
        for res in chain:
            atoms = chosen_atoms(res)
            if not atoms:
                continue
            uni = uni_of.get((res.entity_id, res.label_seq))
            if uni in exclude_uniprot:
                continue
            is_poly_rec = res.entity_id in receptor_entities and res.entity_type == gemmi.EntityType.Polymer
            is_receptor = False
            is_partner = False
            if mode == "ligand_burial":
                is_receptor = is_poly_rec
                is_partner = res.name == spec["partner"]
            elif mode == "receptor_footprint":
                is_receptor = is_poly_rec
                is_partner = res.entity_type == gemmi.EntityType.Polymer and res.entity_id not in receptor_entities
            elif mode == "protomer_interface":
                # Protomer A1 as focal receptor vs partner protomers A2+A3
                is_receptor = is_poly_rec and chain.name == "A1"
                is_partner = is_poly_rec and chain.name != "A1"
            elif mode == "monomer_surface":
                is_receptor = is_poly_rec
            bucket = receptor if is_receptor else partner if is_partner else None
            if bucket is None:
                continue
            for atom in atoms:
                bucket.append({
                    "xyz": xyz(atom),
                    "element": atom.element.name.upper(),
                    "chain": chain.name,
                    "auth": str(res.seqid.num),
                    "label": res.label_seq,
                    "resname": res.name,
                    "atom": atom.name,
                    "uniprot": uni,
                    "entity": res.entity_id,
                })
    if not receptor:
        raise ValueError(f"{spec['entry_key']} missing receptor atoms")
    if mode != "monomer_surface" and not partner:
        raise ValueError(f"{spec['entry_key']} missing partner atoms")

    rec_xyz = np.stack([a["xyz"] for a in receptor])
    rec_r = np.array([RADII[a["element"]] + 1.4 for a in receptor])
    rec_chains = sorted({a["chain"] for a in receptor})
    present_u = {a["uniprot"] for a in receptor if a["uniprot"] is not None}
    missing_mature_core = [u - SIGNAL_PEPTIDE for u in range(48, 419) if u not in present_u]
    rcl_missing = [m for m in range(342, 359) if (m + SIGNAL_PEPTIDE) not in present_u]

    summary = {
        "entry_key": spec["entry_key"],
        "pdb": pid,
        "group": spec["group"],
        "sasa_mode": mode,
        "title": info["struct"]["title"],
        "method": info["rcsb_entry_info"]["experimental_method"],
        "resolution_A": info["rcsb_entry_info"]["resolution_combined"][0],
        "release_date": info["rcsb_accession_info"]["initial_release_date"][:10],
        "receptor_uniprot": "P01009",
        "partner": spec["partner"],
        "assembly": assembly.name,
        "assembly_description": assembly.oligomeric_details,
        "receptor_chains": ",".join(rec_chains),
        "n_receptor_chains": len(rec_chains),
        "receptor_atoms": len(receptor),
        "partner_atoms": len(partner),
        "mapped_residues": len(present_u),
        "missing_mature_24_394_count": len(missing_mature_core),
        "missing_rcl_342_358_count": len(rcl_missing),
        "crystal_sym_contacts_4p5A": sym_contacts,
        "mature_mutations_vs_P01009": ",".join(sorted(mismatch_pos)),
        "note": spec["note"],
    }

    residue_map_out = {}
    atom_rows = []

    if mode == "monomer_surface":
        rec_free = sasa_single(rec_xyz, rec_r)
        for n_pts in (160, 960):
            fa = rec_free[n_pts]
            summary[f"receptor_free_sasa_{n_pts}"] = float(fa.sum())
            summary[f"receptor_delta_sasa_{n_pts}"] = 0.0
            summary[f"delta_sasa_{n_pts}"] = 0.0
            for atom, fv in zip(receptor, fa):
                atom[f"free_sasa_{n_pts}"] = float(fv)
                atom[f"bound_sasa_{n_pts}"] = float(fv)
                atom[f"delta_sasa_{n_pts}"] = 0.0
        summary["receptor_sasa_sensitivity_A2"] = summary["receptor_free_sasa_960"] - summary["receptor_free_sasa_160"]
        summary["sasa_sensitivity_A2"] = summary["receptor_sasa_sensitivity_A2"]
    else:
        par_xyz = np.stack([a["xyz"] for a in partner])
        par_r = np.array([RADII[a["element"]] + 1.4 for a in partner])
        rec_sasa = sasa_delta(rec_xyz, rec_r, par_xyz, par_r)
        for n_pts in (160, 960):
            fa, ba, da = rec_sasa[n_pts]
            summary[f"receptor_free_sasa_{n_pts}"] = float(fa.sum())
            summary[f"receptor_delta_sasa_{n_pts}"] = float(da.sum())
            for atom, fv, bv, dv in zip(receptor, fa, ba, da):
                atom[f"free_sasa_{n_pts}"] = float(fv)
                atom[f"bound_sasa_{n_pts}"] = float(bv)
                atom[f"delta_sasa_{n_pts}"] = float(dv)
        summary["receptor_sasa_sensitivity_A2"] = summary["receptor_delta_sasa_960"] - summary["receptor_delta_sasa_160"]

        if mode in ("receptor_footprint", "protomer_interface"):
            summary["delta_sasa_160"] = summary["receptor_delta_sasa_160"]
            summary["delta_sasa_960"] = summary["receptor_delta_sasa_960"]
            summary["sasa_sensitivity_A2"] = summary["receptor_sasa_sensitivity_A2"]
        else:
            lig_sasa = sasa_delta(par_xyz, par_r, rec_xyz, rec_r)
            for n_pts in (160, 960):
                fa, ba, da = lig_sasa[n_pts]
                summary[f"free_sasa_{n_pts}"] = float(fa.sum())
                summary[f"bound_sasa_{n_pts}"] = float(ba.sum())
                summary[f"delta_sasa_{n_pts}"] = float(da.sum())
                summary[f"burial_pct_{n_pts}"] = 100.0 * summary[f"delta_sasa_{n_pts}"] / summary[f"free_sasa_{n_pts}"]
                for atom, bi, di in zip(partner, ba, da):
                    atom[f"bound_sasa_{n_pts}"] = float(bi)
                    atom[f"delta_sasa_{n_pts}"] = float(di)
            summary["sasa_sensitivity_A2"] = summary["delta_sasa_960"] - summary["delta_sasa_160"]
            summary["burial_pct_sensitivity"] = summary["burial_pct_960"] - summary["burial_pct_160"]

            groups = defaultdict(list)
            for index, atom in enumerate(partner):
                groups[(atom["chain"], atom["auth"])].append(index)
                atom_rows.append({
                    "record": "atom", "entry_key": spec["entry_key"], "pdb": pid,
                    "chain": atom["chain"], "auth_seq": atom["auth"], "resname": atom["resname"],
                    "atom": atom["atom"], "element": atom["element"], "uniprot_position": "", "mature_position": "",
                    "delta_sasa_160": atom["delta_sasa_160"], "delta_sasa_960": atom["delta_sasa_960"],
                    "bound_sasa_160": atom["bound_sasa_160"], "bound_sasa_960": atom["bound_sasa_960"],
                })

            if spec.get("run_rays"):
                protein_tree = cKDTree(rec_xyz)
                ch_passed = ch_screened = 0
                xh_passed = xh_screened = 0
                best_ch = None
                best_xh = None
                for indexes in groups.values():
                    names = [partner[i]["atom"] for i in indexes]
                    directions = ray_directions(spec["partner"], names, par_xyz[indexes])
                    for index in indexes:
                        atom = partner[index]
                        if atom["element"] not in ("C", "N", "O"):
                            continue
                        rtype = f"{atom['element']}-H"
                        for hydrogen, vector in directions.get(atom["atom"], []):
                            probes = atom["xyz"] + np.array([1.5, 3.0, 4.5])[:, None] * vector
                            clear = protein_tree.query(probes)[0]
                            ok = bool(np.min(clear) >= 2.20)
                            xh_screened += 1
                            xh_passed += int(ok)
                            if atom["element"] == "C":
                                ch_screened += 1
                                ch_passed += int(ok)
                            row = {
                                "record": "ray", "entry_key": spec["entry_key"], "pdb": pid,
                                "chain": atom["chain"], "auth_seq": atom["auth"],
                                "resname": atom["resname"], "atom": atom["atom"], "element": atom["element"],
                                "ray_type": rtype,
                                "hydrogen": hydrogen, "d15": float(clear[0]), "d30": float(clear[1]),
                                "d45": float(clear[2]), "minimum_clearance_A": float(np.min(clear)),
                                "pass_clear": ok, "bound_sasa_160": atom["bound_sasa_160"],
                                "bound_sasa_960": atom["bound_sasa_960"],
                            }
                            atom_rows.append(row)
                            if ok and atom["bound_sasa_960"] > 0:
                                if best_xh is None or row["minimum_clearance_A"] > best_xh["minimum_clearance_A"]:
                                    best_xh = row
                                if atom["element"] == "C" and (best_ch is None or row["minimum_clearance_A"] > best_ch["minimum_clearance_A"]):
                                    best_ch = row
                summary["ch_rays_screened"] = ch_screened
                summary["ch_rays_passed"] = ch_passed
                summary["xh_rays_screened"] = xh_screened
                summary["xh_rays_passed"] = xh_passed
                if best_ch is not None:
                    summary["best_ch_ray_atom"] = best_ch["atom"]
                    summary["best_ch_ray_hydrogen"] = best_ch["hydrogen"]
                    summary["best_ch_ray_clearance_A"] = best_ch["minimum_clearance_A"]
                    summary["best_ch_ray_bound_sasa_960"] = best_ch["bound_sasa_960"]
                if best_xh is not None:
                    summary["best_xh_ray_atom"] = best_xh["atom"]
                    summary["best_xh_ray_type"] = best_xh["ray_type"]
                    summary["best_xh_ray_hydrogen"] = best_xh["hydrogen"]
                    summary["best_xh_ray_clearance_A"] = best_xh["minimum_clearance_A"]
                    summary["best_xh_ray_bound_sasa_960"] = best_xh["bound_sasa_960"]

    for atom in receptor:
        if atom["uniprot"] is None:
            continue
        key = (atom["chain"], atom["uniprot"], atom["resname"])
        row = residue_map_out.setdefault(key, {
            "entry_key": spec["entry_key"], "pdb": pid, "group": spec["group"],
            "receptor_uniprot": "P01009", "chain": atom["chain"],
            "uniprot_position": atom["uniprot"], "mature_position": atom["uniprot"] - SIGNAL_PEPTIDE,
            "resname": atom["resname"],
            "free_sasa_160": 0.0, "free_sasa_960": 0.0,
            "bound_sasa_160": 0.0, "bound_sasa_960": 0.0,
            "delta_sasa_160": 0.0, "delta_sasa_960": 0.0,
        })
        row["free_sasa_160"] += atom["free_sasa_160"]
        row["free_sasa_960"] += atom["free_sasa_960"]
        row["bound_sasa_160"] += atom["bound_sasa_160"]
        row["bound_sasa_960"] += atom["bound_sasa_960"]
        row["delta_sasa_160"] += atom["delta_sasa_160"]
        row["delta_sasa_960"] += atom["delta_sasa_960"]
        if mode in ("receptor_footprint", "protomer_interface") and atom["delta_sasa_960"] > 0:
            atom_rows.append({
                "record": "atom", "entry_key": spec["entry_key"], "pdb": pid,
                "chain": atom["chain"], "auth_seq": atom["auth"], "resname": atom["resname"],
                "atom": atom["atom"], "element": atom["element"],
                "uniprot_position": atom["uniprot"], "mature_position": atom["uniprot"] - SIGNAL_PEPTIDE,
                "delta_sasa_160": atom["delta_sasa_160"], "delta_sasa_960": atom["delta_sasa_960"],
                "bound_sasa_160": atom["bound_sasa_160"], "bound_sasa_960": atom["bound_sasa_960"],
            })

    # Record summed cryptic-pocket free SASA (960-pt) to quantify apo-to-holo pocket opening
    pocket_rows = [r for r in residue_map_out.values() if r["uniprot_position"] in CRYPTIC_POCKET_UNIPROT]
    pocket_free = sum(r["free_sasa_960"] for r in pocket_rows)
    pocket_delta = sum(r["delta_sasa_960"] for r in pocket_rows)
    summary["cryptic_pocket_present_count"] = len(pocket_rows)
    summary["cryptic_pocket_free_sasa_960"] = pocket_free
    summary["cryptic_pocket_delta_sasa_960"] = pocket_delta

    return summary, atom_rows, list(residue_map_out.values())


def main():
    ref_seq = sequence("P01009")
    summaries, atoms, residues = [], [], []
    for spec in STRUCTURES:
        print("structure", spec["entry_key"], flush=True)
        summary, atom_rows, res_rows = collect(spec, ref_seq)
        summaries.append(summary)
        atoms.extend(atom_rows)
        residues.extend(res_rows)
        msg = (
            f"  delta_960={summary['delta_sasa_960']:.2f} A2 (sens={summary['sasa_sensitivity_A2']:+.2f}) "
            f"rec_delta_960={summary['receptor_delta_sasa_960']:.2f} A2 pocket_free={summary['cryptic_pocket_free_sasa_960']:.2f}"
        )
        if "burial_pct_960" in summary:
            msg += f" burial={summary['burial_pct_960']:.2f}% (160d={summary['burial_pct_sensitivity']:+.2f}pp)"
        if "xh_rays_screened" in summary:
            msg += (
                f" C-H={summary['ch_rays_passed']}/{summary['ch_rays_screened']}"
                f" X-H={summary['xh_rays_passed']}/{summary['xh_rays_screened']}"
                f" best_xh={summary.get('best_xh_ray_atom')}-{summary.get('best_xh_ray_hydrogen')} ({summary.get('best_xh_ray_clearance_A', 0):.3f}A)"
            )
        print(msg, flush=True)

    shifts = compute_pocket_shifts()
    # Merge shifts onto holo residue records
    shift_lookup = shifts.set_index(["holo_pdb", "uniprot_position"]).to_dict("index")
    for r in residues:
        info = shift_lookup.get((r["pdb"], r["uniprot_position"]))
        if info:
            r["apo8PI2_ca_shift_A"] = info["ca_shift_A"]
            r["apo8PI2_heavy_rmsd_A"] = info["heavy_rmsd_A"]
            r["apo8PI2_max_shift_A"] = info["max_atom_shift_A"]
            r["apo8PI2_max_shift_atom"] = info["max_shift_atom"]
    # Add max pocket shift summary onto holo summaries
    for s in summaries:
        sub = shifts[shifts.holo_pdb == s["pdb"]]
        if not sub.empty:
            top = sub.sort_values("max_atom_shift_A", ascending=False).iloc[0]
            s["apo8PI2_core_ca_rmsd_A"] = float(top["core_ca_rmsd_A"])
            s["apo8PI2_top_shift_mature_pos"] = int(top["mature_position"])
            s["apo8PI2_top_shift_A"] = float(top["max_atom_shift_A"])
            s["apo8PI2_top_shift_atom"] = str(top["max_shift_atom"])

    # Check 960 vs 160 fractional burial rank order across ligand_burial entries
    sf = pd.DataFrame(summaries)
    lig_sf = sf[sf.sasa_mode == "ligand_burial"].copy()
    r960 = list(lig_sf.sort_values("burial_pct_960", ascending=False).entry_key)
    r160 = list(lig_sf.sort_values("burial_pct_160", ascending=False).entry_key)
    print(f"Ligand fractional burial rank 960={r960} vs 160={r160} (identical={r960 == r160})")

    sf.to_csv(ROOT / "serpina1_pdb_sasa_summary.csv", index=False, float_format="%.6g")
    pd.DataFrame(atoms).to_csv(ROOT / "serpina1_pdb_atom_sasa.csv", index=False, float_format="%.6g")

    rf = pd.DataFrame(residues)
    rf["is_cryptic_pocket"] = rf["uniprot_position"].isin(CRYPTIC_POCKET_UNIPROT)
    rf["is_landmark"] = rf["uniprot_position"].isin(AAT_LANDMARKS_UNIPROT)
    rf = rf[(rf["delta_sasa_960"] > 0) | (rf["delta_sasa_160"] > 0) | rf["is_cryptic_pocket"] | rf["is_landmark"]].copy()
    rf.to_csv(ROOT / "serpina1_pdb_pocket_residues.csv", index=False, float_format="%.6g")
    print(f"Exported {len(sf)} summaries, {len(atoms)} atom/ray rows, {len(rf)} pocket/landmark residue rows.")

    # Report raw, matched-19, RCL-ablated, and full-RCL pocket exposure ratios + overlap sensitivity
    sm_idx = sf.set_index("entry_key")
    p9_sum = float(sm_idx.loc["9ZRW_BMN349", "cryptic_pocket_free_sasa_960"])
    p8_raw = float(sm_idx.loc["8PI2_Apo_C232S", "cryptic_pocket_free_sasa_960"])
    p8_abl = float(sm_idx.loc["8PI2_RCL_ablated", "cryptic_pocket_free_sasa_960"])
    p7n_sum = float(sm_idx.loc["7NPL_Cmpd11", "cryptic_pocket_free_sasa_960"])
    p8_19 = float(rf[(rf.entry_key == "8PI2_Apo_C232S") & rf.is_cryptic_pocket & (rf.mature_position != 342)]["free_sasa_960"].sum())
    print(
        f"Pocket exposure ratios vs 8PI2: raw(20 vs 19)={p9_sum/p8_raw:.3f}x ({p9_sum:.2f}/{p8_raw:.2f}), "
        f"matched-19 unablated={p9_sum/p8_19:.3f}x ({p9_sum:.2f}/{p8_19:.2f}), "
        f"RCL-ablated 8PI2(342-357 removed)={p9_sum/p8_abl:.3f}x ({p9_sum:.2f}/{p8_abl:.2f}), "
        f"full-RCL 7NPL/8PI2={p7n_sum/p8_raw:.3f}x ({p7n_sum:.2f}/{p8_raw:.2f})"
    )
    p9_df = rf[rf.entry_key == "9ZRW_BMN349"]
    p3_df = rf[rf.entry_key == "3T1P_Trimer_asm1"]
    for cut in (1.0, 1.5):
        s9 = set(p9_df[p9_df.delta_sasa_960 > cut].mature_position)
        s3 = set(p3_df[p3_df.delta_sasa_960 > cut].mature_position)
        print(f"Overlap 9ZRW vs 3T1P at delta_sasa_960 > {cut:.1f} A2: {len(s9 & s3)}/{len(s9)}")
    print("\nTop apo 8PI2 -> holo 9ZRW pocket side-chain shifts:")
    print(shifts[shifts.holo_pdb == "9ZRW"].sort_values("max_atom_shift_A", ascending=False).head(8).to_string(index=False))


if __name__ == "__main__":
    main()
