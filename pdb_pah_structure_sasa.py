"""Biological-assembly 960-point SASA analysis, Fe coordination audit, full-length IAS steric compatibility, ClinVar pocket overlay, and 3-step exit-vector screen across 12 human PAH (P00439) structures."""
from collections import defaultdict
import json

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import hypergeom

from primary import ROOT, fetch, table, uniprot_sequence

RADII = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "SE": 1.90, "I": 1.98,
    "FE": 1.40,
}

# 12 distinct human PAH (UniProt P00439, 452 aa) crystal structures across 16 biological-assembly evaluations
STRUCTURES = [
    # Group A: Late-2026 catalytic pharmacological chaperones (focal discoveries)
    {
        "entry_key": "9Z5Z_A1C05", "pdb": "9Z5Z", "group": "chaperone_2026",
        "receptor_uniprot": "P00439", "partner": "A1C05", "partner_chain_seq": ("A1", 501),
        "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "Focal Oct 2026 Compound 3S (A1C05) bound to human PAH catalytic domain (1.92 A X-ray; released 2026-10-21; monodentate imidazole NAS-Fe 1.96 A)",
    },
    {
        "entry_key": "9T1O_5OG", "pdb": "9T1O", "group": "chaperone_2026",
        "receptor_uniprot": "P00439", "partner": "5OG", "partner_chain_seq": ("A1", 502),
        "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "Focal Sep 2026 Belinostat (5OG) bound to human PAH catalytic domain (1.94 A X-ray; released 2026-09-02; PMID 41990466; monodentate O3-Fe 1.95 A with long secondary O4-Fe 2.69 A)",
    },
    {
        "entry_key": "4ANP_3QI", "pdb": "4ANP", "group": "chaperone_benchmark",
        "receptor_uniprot": "P00439", "partner": "3QI", "partner_chain_seq": ("A1", 1427),
        "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "Benchmark pharmacological chaperone III (3QI) in human PAH catalytic domain (2.11 A X-ray; PMID 22549968; pyridine NAJ-Fe 2.12 A)",
    },
    # Group B: Catalytic domain apo, cofactor (BH4/BH2), and ternary substrate-analog benchmarks
    {
        "entry_key": "6HPO_cat_apo", "pdb": "6HPO", "group": "catalytic_benchmark",
        "receptor_uniprot": "P00439", "partner": "none",
        "mode": "monomer_surface", "assembly": "1",
        "note": "High-resolution apo human PAH catalytic domain with Fe (1.67 A X-ray; PMID 31118288)",
    },
    {
        "entry_key": "1J8U_H4B", "pdb": "1J8U", "group": "cofactor_substrate",
        "receptor_uniprot": "P00439", "partner": "H4B", "partner_chain_seq": ("A1", 429),
        "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "Ultra-high-resolution human PAH catalytic domain + Fe(II) + BH4 cofactor (H4B; 1.50 A X-ray; PMID 11718561)",
    },
    {
        "entry_key": "1MMK_H4B", "pdb": "1MMK", "group": "cofactor_substrate",
        "receptor_uniprot": "P00439", "partner": "H4B", "partner_chain_seq": ("A1", 1427),
        "mode": "ligand_burial", "assembly": "1", "run_rays": False,
        "note": "Ternary human PAH catalytic domain + Fe(II) + BH4 + THA substrate analog: BH4 footprint (2.00 A X-ray; PMID 14568534)",
    },
    {
        "entry_key": "1MMK_TIH", "pdb": "1MMK", "group": "cofactor_substrate",
        "receptor_uniprot": "P00439", "partner": "TIH", "partner_chain_seq": ("A1", 428),
        "mode": "ligand_burial", "assembly": "1", "run_rays": False,
        "note": "Ternary human PAH catalytic domain + Fe(II) + BH4 + 3-(2-thienyl)-L-alanine (THA/TIH) substrate footprint (2.00 A X-ray; PMID 14568534)",
    },
    {
        "entry_key": "1MMT_NLE", "pdb": "1MMT", "group": "cofactor_substrate",
        "receptor_uniprot": "P00439", "partner": "NLE", "partner_chain_seq": ("A1", 1427),
        "mode": "ligand_burial", "assembly": "1", "run_rays": False,
        "note": "Ternary human PAH catalytic domain + Fe(II) + BH4 + L-norleucine (NLE) substrate analog footprint (2.00 A X-ray; PMID 14568534)",
    },
    {
        "entry_key": "1TDW_A313T_apo", "pdb": "1TDW", "group": "mutant_benchmark",
        "receptor_uniprot": "P00439", "partner": "none",
        "mode": "monomer_surface", "assembly": "1",
        "note": "BH4-responsive PKU mutant A313T catalytic domain apo with Fe (2.10 A X-ray; PMID 15557004)",
    },
    {
        "entry_key": "1TG2_A313T_H2B", "pdb": "1TG2", "group": "mutant_benchmark",
        "receptor_uniprot": "P00439", "partner": "H2B", "partner_chain_seq": ("A1", 426),
        "mode": "ligand_burial", "assembly": "1", "run_rays": False,
        "note": "BH4-responsive PKU mutant A313T catalytic domain + 7,8-dihydrobiopterin (BH2/H2B; 2.20 A X-ray; PMID 15557004)",
    },
    # Group C: Full-length human PAH tetramers (resting BH4-bound 6HYC vs resting apo 6N1K) & ACT regulatory domain (5FII)
    {
        "entry_key": "6HYC_tetramer_H4B", "pdb": "6HYC", "group": "full_length_tetramer",
        "receptor_uniprot": "P00439", "partner": "H4B", "partner_chain_seq": ("D1", 501),
        "mode": "ligand_burial", "assembly": "1", "run_rays": False,
        "note": "Full-length human PAH resting tetramer + BH4 (D1:501 H4B; 3.18 A X-ray; PMID 31118288); captures IAS Ser23 cap over BH4",
    },
    {
        "entry_key": "6HYC_tetramer_interface", "pdb": "6HYC", "group": "full_length_tetramer",
        "receptor_uniprot": "P00439", "partner": "other_chains", "restrict_receptor_chain": "D1",
        "mode": "chain_interface", "assembly": "1",
        "note": "Full-length human PAH BH4-bound tetramer inter-subunit burial of chain D1 against C1/D2/C2 (3.18 A X-ray; PMID 31118288)",
    },
    {
        "entry_key": "6HYC_ACT_cat_intra", "pdb": "6HYC", "group": "full_length_tetramer",
        "receptor_uniprot": "P00439", "partner": "domain_1_117", "restrict_receptor_chain": "D1",
        "mode": "intramolecular_domain", "assembly": "1",
        "note": "Full-length 6HYC chain D1 intramolecular burial of catalytic domain (118-410) by regulatory ACT+IAS domain (1-117)",
    },
    {
        "entry_key": "6N1K_tetramer_interface", "pdb": "6N1K", "group": "full_length_tetramer",
        "receptor_uniprot": "P00439", "partner": "other_chains", "restrict_receptor_chain": "A1",
        "mode": "chain_interface", "assembly": "1",
        "note": "Full-length human PAH resting apo tetramer inter-subunit burial of chain A1 against B1/C1/D1 (3.06 A X-ray; PMID 31076506; engineered Cys->Ser)",
    },
    {
        "entry_key": "6N1K_ACT_cat_intra", "pdb": "6N1K", "group": "full_length_tetramer",
        "receptor_uniprot": "P00439", "partner": "domain_1_117", "restrict_receptor_chain": "A1",
        "mode": "intramolecular_domain", "assembly": "1",
        "note": "Full-length 6N1K chain A1 intramolecular burial of catalytic domain (118-410) by regulatory ACT+IAS domain (1-117)",
    },
    {
        "entry_key": "5FII_ACT_dimer_interface", "pdb": "5FII", "group": "act_allosteric",
        "receptor_uniprot": "P00439", "partner": "other_chains", "restrict_receptor_chain": "A1",
        "mode": "chain_interface", "assembly": "1",
        "note": "Activated human PAH ACT regulatory homodimer interface between A1 and C1 (1.80 A X-ray; PMID 27049649)",
    },
    {
        "entry_key": "5FII_ACT_allosteric_PHE", "pdb": "5FII", "group": "act_allosteric",
        "receptor_uniprot": "P00439", "partner": "PHE", "partner_chain_seq": ("A1", 901),
        "mode": "ligand_burial", "assembly": "1", "run_rays": False,
        "note": "Allosteric L-phenylalanine (A1:901 PHE) bound across the activated ACT homodimer interface (1.80 A X-ray; PMID 27049649)",
    },
]

CATALYTIC_PDBS = ["9Z5Z", "9T1O", "4ANP", "6HPO", "1J8U", "1MMK", "1MMT", "1TDW", "1TG2", "6HYC", "6N1K"]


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


def sasa_subset(all_xyz, all_r, eval_idx):
    tree = cKDTree(all_xyz)
    max_r = float(all_r.max())
    eval_idx = np.asarray(eval_idx, dtype=int)
    res = {}
    for n_points, points in SPHERES.items():
        free = np.empty(len(eval_idx), dtype=int)
        for pos, i in enumerate(eval_idx):
            shell = all_xyz[i] + points * all_r[i]
            near = [j for j in tree.query_ball_point(all_xyz[i], all_r[i] + max_r) if j != i]
            free[pos] = len(points) if not near else int((cdist(shell, all_xyz[near]) >= all_r[near]).all(1).sum())
        res[n_points] = areas(free, all_r[eval_idx], n_points)
    return res


def sasa_delta_fast(target_xyz, target_r, other_xyz, other_r, force_free_idx=None):
    n_t = len(target_xyz)
    o_tree = cKDTree(other_xyz)
    o_max = float(other_r.max())
    t_max = float(target_r.max())
    near_o_lists = o_tree.query_ball_point(target_xyz, target_r + o_max)
    contact_mask = np.array([len(lst) > 0 for lst in near_o_lists], dtype=bool)
    eval_mask = contact_mask.copy()
    if force_free_idx is not None:
        eval_mask[force_free_idx] = True
    eval_idx = np.where(eval_mask)[0]

    both_xyz = np.vstack([target_xyz, other_xyz])
    both_r = np.concatenate([target_r, other_r])
    t_tree = cKDTree(target_xyz)
    b_tree = cKDTree(both_xyz)
    b_max = max(t_max, o_max)

    res = {}
    for n_points, points in SPHERES.items():
        fa = np.zeros(n_t, dtype=float)
        ba = np.zeros(n_t, dtype=float)
        da = np.zeros(n_t, dtype=float)
        for i in eval_idx:
            shell = target_xyz[i] + points * target_r[i]
            t_near = [j for j in t_tree.query_ball_point(target_xyz[i], target_r[i] + t_max) if j != i]
            f_cnt = len(points) if not t_near else int((cdist(shell, target_xyz[t_near]) >= target_r[t_near]).all(1).sum())
            f_val = float(4.0 * np.pi * (target_r[i] ** 2) * f_cnt / n_points)
            fa[i] = f_val
            if contact_mask[i]:
                b_near = [j for j in b_tree.query_ball_point(target_xyz[i], target_r[i] + b_max) if j != i]
                b_cnt = len(points) if not b_near else int((cdist(shell, both_xyz[b_near]) >= both_r[b_near]).all(1).sum())
                b_val = float(4.0 * np.pi * (target_r[i] ** 2) * b_cnt / n_points)
                ba[i] = b_val
                da[i] = f_val - b_val
            else:
                ba[i] = f_val
                da[i] = 0.0
        res[n_points] = (fa, ba, da)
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
    atom_meta = {r["atom_id"]: r for r in table(block, "_chem_comp_atom.")}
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
        hs = sorted(h for h in graph[atom] if h.startswith("H") and h in ideal)
        arom = (atom_meta.get(atom, {}).get("pdbx_aromatic_flag") == "Y")
        # A carbon with >=2 H (sp3 CH2) creates a new stereocenter on substitution; aromatic/sp2 CH (1 H) preserves stereochemistry
        stereo_preserving = (atom_meta.get(atom, {}).get("type_symbol", "").upper() == "C" and arom and len(hs) == 1)
        for hydrogen in hs:
            vector = (ideal[hydrogen] - ideal[atom]) @ rotation
            nrm = np.linalg.norm(vector)
            if nrm > 0:
                out[atom].append((hydrogen, vector / nrm, stereo_preserving))
    return out


def extract_chain_atoms(pid, asm_name, uni_acc, restrict_chain=None, allowed_uniprot=None):
    block, structure = load(pid)
    assembly = next(item for item in structure.assemblies if item.name == asm_name)
    model = gemmi.make_assembly(assembly, structure[0], gemmi.HowToNameCopiedChain.AddNumber)
    uni_of = entity_map(structure[0], residue_map(block, uni_acc))
    rec_entities = {entity for (entity, _), _ in uni_of.items()}
    atoms_out = []
    for ch in model:
        if restrict_chain is not None and ch.name != restrict_chain:
            continue
        for res in ch:
            if res.entity_type != gemmi.EntityType.Polymer or res.entity_id not in rec_entities:
                continue
            u = uni_of.get((res.entity_id, res.label_seq))
            if u is None:
                continue
            if allowed_uniprot is not None and u not in allowed_uniprot:
                continue
            for atom in chosen_atoms(res):
                atoms_out.append({
                    "xyz": xyz(atom), "element": atom.element.name.upper(),
                    "chain": ch.name, "auth": str(res.seqid.num),
                    "resname": res.name, "atom": atom.name, "uniprot": u,
                })
    return atoms_out


def build_fl_reference(pid="6HYC", chain="D1"):
    """Build full-length tetramer KD-tree and chain CA coordinates for steric-clash & ray projection."""
    atoms = extract_chain_atoms(pid, "1", "P00439")
    ca = {a["uniprot"]: a["xyz"] for a in atoms if a["chain"] == chain and a["atom"] == "CA"}
    ias = [a for a in atoms if a["chain"] == chain and a["uniprot"] <= 33]
    all_xyz = np.stack([a["xyz"] for a in atoms])
    return ca, ias, cKDTree(all_xyz)


def measure_fe_coordination(model, uni_of, partner_atoms, chain_name="A1"):
    """Measure catalytic Fe distance to His285/His290/Glu330 and to bound ligand atoms, recording RCSB CCD FE/FE2 assignment."""
    fe_pts = []
    fe_names = []
    cat_triad = defaultdict(list)
    for ch in model:
        if ch.name != chain_name:
            continue
        for res in ch:
            if res.name in ("FE", "FE2"):
                fe_names.append(res.name)
                for a in res:
                    fe_pts.append(xyz(a))
            elif res.entity_type == gemmi.EntityType.Polymer:
                u = uni_of.get((res.entity_id, res.label_seq))
                if u in (285, 290, 330):
                    for a in chosen_atoms(res):
                        if a.element.name.upper() in ("N", "O"):
                            cat_triad[u].append((a.name, xyz(a)))
    if not fe_pts:
        return {"fe_ccd_resname": "none"}
    fe = fe_pts[0]
    out = {"fe_ccd_resname": fe_names[0]}
    for pos in (285, 290, 330):
        if cat_triad[pos]:
            dmin = min(float(np.linalg.norm(fe - p)) for _, p in cat_triad[pos])
            out[f"fe_dist_{pos}_A"] = dmin
    if partner_atoms:
        dists = sorted((float(np.linalg.norm(fe - a["xyz"])), a["atom"], a["element"]) for a in partner_atoms)
        out["fe_lig_min_A"] = dists[0][0]
        out["fe_lig_closest_atom"] = f"{dists[0][1]}({dists[0][2]})"
        if len(dists) > 1:
            out["fe_lig_second_A"] = dists[1][0]
            out["fe_lig_second_atom"] = f"{dists[1][1]}({dists[1][2]})"
    return out


def collect(spec, ref_seq, fl_refs, eval_uniprot_set=None, allowed_uniprot_filter=None):
    pid = spec["pdb"]
    uni_acc = spec["receptor_uniprot"]
    block, structure = load(pid)
    info = meta(pid)
    assembly = next(item for item in structure.assemblies if item.name == spec["assembly"])
    model = gemmi.make_assembly(assembly, structure[0], gemmi.HowToNameCopiedChain.AddNumber)
    strand_map = residue_map(block, uni_acc)
    uni_of = entity_map(structure[0], strand_map)
    receptor_entities = {entity for (entity, _), _ in uni_of.items()}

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
                mismatch_pos.add(f"{ref_seq[u - 1]}{u}{aa_map[res.name]}")

    mode = spec["mode"]
    # Crystal symmetry-mate contact check for X-ray ligand complexes
    sym_contacts = 0
    if mode == "ligand_burial" and "X-RAY" in (info["rcsb_entry_info"].get("experimental_method") or "").upper():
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

    restrict_rec = spec.get("restrict_receptor_chain")
    p_cs = spec.get("partner_chain_seq")
    receptor, partner = [], []
    for chain in model:
        for res in chain:
            atoms = chosen_atoms(res)
            if not atoms:
                continue
            uni = uni_of.get((res.entity_id, res.label_seq))
            is_poly = (res.entity_id in receptor_entities and res.entity_type == gemmi.EntityType.Polymer)
            if allowed_uniprot_filter is not None and is_poly and uni not in allowed_uniprot_filter:
                continue
            is_receptor = False
            is_partner = False
            if mode == "ligand_burial":
                is_receptor = is_poly
                if p_cs is not None:
                    is_partner = (res.name == spec["partner"] and chain.name == p_cs[0] and res.seqid.num == p_cs[1])
                else:
                    is_partner = (res.name == spec["partner"])
            elif mode == "chain_interface":
                is_receptor = is_poly and chain.name == restrict_rec
                is_partner = is_poly and chain.name != restrict_rec
            elif mode == "intramolecular_domain":
                # Catalytic domain (118-410) buried by ACT+IAS regulatory domain (1-117) on same chain
                is_receptor = is_poly and chain.name == restrict_rec and uni is not None and (118 <= uni <= 410)
                is_partner = is_poly and chain.name == restrict_rec and uni is not None and (1 <= uni <= 117)
            elif mode == "monomer_surface":
                is_receptor = is_poly and (restrict_rec is None or chain.name == restrict_rec)
            bucket = receptor if is_receptor else partner if is_partner else None
            if bucket is None:
                continue
            for atom in atoms:
                bucket.append({
                    "xyz": xyz(atom), "element": atom.element.name.upper(),
                    "chain": chain.name, "auth": str(res.seqid.num),
                    "label": res.label_seq, "resname": res.name,
                    "atom": atom.name, "uniprot": uni,
                })
    if not receptor:
        raise ValueError(f"{spec['entry_key']} missing receptor atoms")
    if mode != "monomer_surface" and not partner:
        raise ValueError(f"{spec['entry_key']} missing partner atoms")

    rec_xyz = np.stack([a["xyz"] for a in receptor])
    rec_r = np.array([RADII[a["element"]] + 1.4 for a in receptor])
    rec_chains = sorted({a["chain"] for a in receptor})
    present_u = {a["uniprot"] for a in receptor if a["uniprot"] is not None}
    cit = info.get("rcsb_primary_citation") or {}
    j_abbrev = cit.get("rcsb_journal_abbrev") or ""

    summary = {
        "entry_key": spec["entry_key"],
        "pdb": pid,
        "group": spec["group"],
        "sasa_mode": mode,
        "title": info["struct"]["title"],
        "method": info["rcsb_entry_info"]["experimental_method"],
        "resolution_A": info["rcsb_entry_info"]["resolution_combined"][0],
        "release_date": info["rcsb_accession_info"]["initial_release_date"][:10],
        "rcsb_citation_journal": j_abbrev,
        "rcsb_citation_title": cit.get("title") or "",
        "receptor_uniprot": uni_acc,
        "partner": spec["partner"],
        "assembly": assembly.name,
        "assembly_description": assembly.oligomeric_details,
        "receptor_chains": ",".join(rec_chains),
        "n_receptor_chains": len(rec_chains),
        "receptor_atoms": len(receptor),
        "partner_atoms": len(partner),
        "mapped_residues": len(present_u),
        "crystal_sym_contacts_4p5A": sym_contacts,
        "mutations_vs_uniprot": ",".join(sorted(mismatch_pos)),
        "note": spec["note"],
    }

    # Measure active-site Fe coordination where applicable
    fe_chain = p_cs[0] if p_cs else (restrict_rec or "A1")
    fe_info = measure_fe_coordination(model, uni_of, partner if mode == "ligand_burial" else None, chain_name=fe_chain)
    summary.update(fe_info)

    # Full-length IAS steric compatibility check for catalytic-domain ligands (superpose onto 6HYC D1 and 6N1K A1)
    tf_6hyc = None
    if mode == "ligand_burial" and pid == "6HYC":
        lig_pts = np.stack([a["xyz"] for a in partner])
        ias_pts = np.stack([a["xyz"] for a in fl_refs["6HYC"][1]])
        dmat = cdist(lig_pts, ias_pts)
        mi = np.unravel_index(np.argmin(dmat), dmat.shape)
        cl_lig = partner[mi[0]]["atom"]
        cl_ias = fl_refs["6HYC"][1][mi[1]]
        summary["ias_6HYC_ca_rmsd_A"] = 0.0
        summary["ias_6HYC_min_dist_A"] = float(dmat[mi])
        summary["ias_6HYC_closest_pair"] = f"{cl_lig}-{cl_ias['resname']}{cl_ias['uniprot']}.{cl_ias['atom']}"
        summary["ias_6HYC_pairs_lt2p5A"] = int((dmat < 2.5).sum())
        summary["ias_6HYC_pairs_lt4p0A"] = int((dmat < 4.0).sum())
        summary["ias_clash_threshold_A"] = 2.5
    if mode == "ligand_burial" and pid in ("9Z5Z", "9T1O", "4ANP", "1J8U", "1MMK", "1MMT", "1TG2"):
        rec_ca = {a["uniprot"]: a["xyz"] for a in receptor if a["chain"] == p_cs[0] and a["atom"] == "CA"}
        lig_pts = np.stack([a["xyz"] for a in partner])
        for fl_pid, (fl_ca, fl_ias, _) in fl_refs.items():
            common = sorted(set(rec_ca) & set(fl_ca) & set(range(125, 415)))
            P = np.array([rec_ca[i] for i in common])
            Q = np.array([fl_ca[i] for i in common])
            cP, cQ = P.mean(0), Q.mean(0)
            R = fit(P, Q)
            rmsd = float(np.sqrt(np.mean(np.sum(((P - cP) @ R + cQ - Q) ** 2, axis=1))))
            lp_tf = (lig_pts - cP) @ R + cQ
            if fl_pid == "6HYC":
                tf_6hyc = (cP, cQ, R)
            ias_pts = np.stack([a["xyz"] for a in fl_ias])
            dmat = cdist(lp_tf, ias_pts)
            min_idx = np.unravel_index(np.argmin(dmat), dmat.shape)
            min_d = float(dmat[min_idx])
            cl_lig = partner[min_idx[0]]["atom"]
            cl_ias = fl_ias[min_idx[1]]
            summary[f"ias_{fl_pid}_ca_rmsd_A"] = rmsd
            summary[f"ias_{fl_pid}_min_dist_A"] = min_d
            summary[f"ias_{fl_pid}_closest_pair"] = f"{cl_lig}-{cl_ias['resname']}{cl_ias['uniprot']}.{cl_ias['atom']}"
            summary[f"ias_{fl_pid}_pairs_lt2p5A"] = int((dmat < 2.5).sum())
            summary[f"ias_{fl_pid}_pairs_lt4p0A"] = int((dmat < 4.0).sum())
            summary["ias_clash_threshold_A"] = 2.5

    force_idx = None
    if eval_uniprot_set is not None:
        force_idx = np.array([i for i, a in enumerate(receptor) if a["uniprot"] in eval_uniprot_set], dtype=int)

    atom_rows = []
    residue_map_out = {}

    if mode == "monomer_surface":
        e_idx = force_idx if (force_idx is not None and len(force_idx) > 0) else np.arange(len(receptor))
        rec_free = sasa_subset(rec_xyz, rec_r, e_idx)
        for n_pts in (160, 960):
            full_fa = np.zeros(len(receptor), dtype=float)
            full_fa[e_idx] = rec_free[n_pts]
            summary[f"receptor_free_sasa_{n_pts}"] = float(full_fa.sum())
            summary[f"receptor_delta_sasa_{n_pts}"] = 0.0
            summary[f"delta_sasa_{n_pts}"] = 0.0
            for atom, fv in zip(receptor, full_fa):
                atom[f"free_sasa_{n_pts}"] = float(fv)
                atom[f"bound_sasa_{n_pts}"] = float(fv)
                atom[f"delta_sasa_{n_pts}"] = 0.0
        summary["receptor_sasa_sensitivity_A2"] = summary["receptor_free_sasa_960"] - summary["receptor_free_sasa_160"]
        summary["sasa_sensitivity_A2"] = summary["receptor_sasa_sensitivity_A2"]
    else:
        par_xyz = np.stack([a["xyz"] for a in partner])
        par_r = np.array([RADII[a["element"]] + 1.4 for a in partner])
        rec_sasa = sasa_delta_fast(rec_xyz, rec_r, par_xyz, par_r, force_free_idx=force_idx)
        for n_pts in (160, 960):
            fa, ba, da = rec_sasa[n_pts]
            summary[f"receptor_free_sasa_{n_pts}"] = float(fa.sum())
            summary[f"receptor_delta_sasa_{n_pts}"] = float(da.sum())
            for atom, fv, bv, dv in zip(receptor, fa, ba, da):
                atom[f"free_sasa_{n_pts}"] = float(fv)
                atom[f"bound_sasa_{n_pts}"] = float(bv)
                atom[f"delta_sasa_{n_pts}"] = float(dv)
        summary["receptor_sasa_sensitivity_A2"] = summary["receptor_delta_sasa_960"] - summary["receptor_delta_sasa_160"]

        if mode in ("chain_interface", "intramolecular_domain"):
            summary["delta_sasa_160"] = summary["receptor_delta_sasa_160"]
            summary["delta_sasa_960"] = summary["receptor_delta_sasa_960"]
            summary["sasa_sensitivity_A2"] = summary["receptor_sasa_sensitivity_A2"]
            par_sasa = sasa_delta_fast(par_xyz, par_r, rec_xyz, rec_r)
            summary["partner_delta_sasa_160"] = float(par_sasa[160][2].sum())
            summary["partner_delta_sasa_960"] = float(par_sasa[960][2].sum())
            summary["total_interface_bsa_960"] = 0.5 * (summary["receptor_delta_sasa_960"] + summary["partner_delta_sasa_960"])
        else:
            lig_sasa = sasa_delta_fast(par_xyz, par_r, rec_xyz, rec_r, force_free_idx=np.arange(len(partner)))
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
                    "atom": atom["atom"], "element": atom["element"], "uniprot_position": "",
                    "delta_sasa_160": atom["delta_sasa_160"], "delta_sasa_960": atom["delta_sasa_960"],
                    "bound_sasa_160": atom["bound_sasa_160"], "bound_sasa_960": atom["bound_sasa_960"],
                })

            if spec.get("run_rays"):
                protein_tree = cKDTree(rec_xyz)
                fl_tree = fl_refs["6HYC"][2] if tf_6hyc is not None else None
                ch_passed = ch_screened = xh_passed = xh_screened = 0
                fl_passed = sp_fl_passed = 0
                best_ch = best_sp_fl = None
                for indexes in groups.values():
                    names = [partner[i]["atom"] for i in indexes]
                    directions = ray_directions(spec["partner"], names, par_xyz[indexes])
                    for index in indexes:
                        atom = partner[index]
                        if atom["element"] not in ("C", "N", "O"):
                            continue
                        rtype = f"{atom['element']}-H"
                        for hydrogen, vector, stereo_pres in directions.get(atom["atom"], []):
                            probes = atom["xyz"] + np.array([1.5, 3.0, 4.5])[:, None] * vector
                            clear = protein_tree.query(probes)[0]
                            ok = bool(np.min(clear) >= 2.20)
                            fl_min = np.nan
                            fl_ok = False
                            if fl_tree is not None and tf_6hyc is not None:
                                cP, cQ, R = tf_6hyc
                                probes_fl = (probes - cP) @ R + cQ
                                fl_clear = fl_tree.query(probes_fl)[0]
                                fl_min = float(np.min(fl_clear))
                                fl_ok = bool(ok and fl_min >= 2.20)
                            xh_screened += 1
                            xh_passed += int(ok)
                            if atom["element"] == "C":
                                ch_screened += 1
                                ch_passed += int(ok)
                                fl_passed += int(fl_ok)
                                if fl_ok and stereo_pres:
                                    sp_fl_passed += 1
                            row = {
                                "record": "ray", "entry_key": spec["entry_key"], "pdb": pid,
                                "chain": atom["chain"], "auth_seq": atom["auth"],
                                "resname": atom["resname"], "atom": atom["atom"], "element": atom["element"],
                                "ray_type": rtype, "hydrogen": hydrogen,
                                "stereo_preserving": bool(stereo_pres),
                                "d15": float(clear[0]), "d30": float(clear[1]), "d45": float(clear[2]),
                                "minimum_clearance_A": float(np.min(clear)),
                                "pass_clear": ok,
                                "fl_6HYC_min_clearance_A": fl_min,
                                "pass_fl_6HYC": fl_ok,
                                "bound_sasa_160": atom["bound_sasa_160"],
                                "bound_sasa_960": atom["bound_sasa_960"],
                            }
                            atom_rows.append(row)
                            if ok and atom["bound_sasa_960"] > 0 and atom["element"] == "C":
                                if best_ch is None or row["minimum_clearance_A"] > best_ch["minimum_clearance_A"]:
                                    best_ch = row
                                if fl_ok and stereo_pres and (best_sp_fl is None or row["fl_6HYC_min_clearance_A"] > best_sp_fl["fl_6HYC_min_clearance_A"]):
                                    best_sp_fl = row
                summary["ch_rays_screened"] = ch_screened
                summary["ch_rays_passed"] = ch_passed
                summary["xh_rays_screened"] = xh_screened
                summary["xh_rays_passed"] = xh_passed
                summary["ch_rays_pass_fl_6HYC"] = fl_passed
                summary["ch_rays_pass_stereo_fl_6HYC"] = sp_fl_passed
                if best_ch is not None:
                    summary["best_ch_ray_atom"] = best_ch["atom"]
                    summary["best_ch_ray_hydrogen"] = best_ch["hydrogen"]
                    summary["best_ch_ray_clearance_A"] = best_ch["minimum_clearance_A"]
                    summary["best_ch_ray_fl_6HYC_A"] = best_ch["fl_6HYC_min_clearance_A"]
                    summary["best_ch_ray_bound_sasa_960"] = best_ch["bound_sasa_960"]
                if best_sp_fl is not None:
                    summary["best_stereo_fl_ray_atom"] = best_sp_fl["atom"]
                    summary["best_stereo_fl_ray_hydrogen"] = best_sp_fl["hydrogen"]
                    summary["best_stereo_fl_ray_cat_A"] = best_sp_fl["minimum_clearance_A"]
                    summary["best_stereo_fl_ray_fl_6HYC_A"] = best_sp_fl["fl_6HYC_min_clearance_A"]
                    summary["best_stereo_fl_ray_bound_sasa_960"] = best_sp_fl["bound_sasa_960"]

    for atom in receptor:
        if atom["uniprot"] is None:
            continue
        key = (atom["chain"], atom["uniprot"], atom["resname"])
        row = residue_map_out.setdefault(key, {
            "entry_key": spec["entry_key"], "pdb": pid, "group": spec["group"],
            "receptor_uniprot": uni_acc, "chain": atom["chain"],
            "uniprot_position": atom["uniprot"], "resname": atom["resname"],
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

    return summary, atom_rows, list(residue_map_out.values()), present_u


def main():
    ref_seq = uniprot_sequence("P00439")
    print(f"Loaded canonical UniProt P00439 sequence ({len(ref_seq)} aa).")
    fl_refs = {
        "6HYC": build_fl_reference("6HYC", "D1"),
        "6N1K": build_fl_reference("6N1K", "A1"),
    }

    # First compute exact coordinate-completeness-matched residue sets across catalytic & full-length models
    cat_sets = {}
    for pid in CATALYTIC_PDBS:
        ch = "D1" if pid == "6HYC" else "A1"
        atoms = extract_chain_atoms(pid, "1", "P00439", restrict_chain=ch)
        cat_sets[pid] = {a["uniprot"] for a in atoms if 118 <= a["uniprot"] <= 410}
    common_cat_pos = sorted(set.intersection(*cat_sets.values()))

    fl_sets = {}
    for pid, ch in [("6HYC", "D1"), ("6N1K", "A1")]:
        atoms = extract_chain_atoms(pid, "1", "P00439", restrict_chain=ch)
        fl_sets[pid] = {a["uniprot"] for a in atoms}
    common_fl_pos = sorted(set.intersection(*fl_sets.values()))
    print(f"Coordinate-completeness-matched sets: common_cat_pos={len(common_cat_pos)} (11 PDBs), common_fl_pos={len(common_fl_pos)} (6HYC vs 6N1K).")

    summaries, atom_rows_all, pocket_rows_all = [], [], []
    for spec in STRUCTURES:
        s, a_rows, p_rows, _ = collect(spec, ref_seq, fl_refs)
        s["common_cat_pos_n"] = len(common_cat_pos)
        s["common_fl_pos_n"] = len(common_fl_pos)
        summaries.append(s)
        atom_rows_all.extend(a_rows)
        pocket_rows_all.extend(p_rows)
        extra = ""
        if s["sasa_mode"] == "ligand_burial":
            extra = f" | burial={s['burial_pct_960']:.2f}% ({s['delta_sasa_960']:.2f} A2) | Fe_min={s.get('fe_lig_min_A', np.nan):.2f}A | IAS_6HYC={s.get('ias_6HYC_min_dist_A', np.nan):.2f}A"
        elif s["sasa_mode"] in ("chain_interface", "intramolecular_domain"):
            extra = f" | rec_dSASA={s['receptor_delta_sasa_960']:.2f} A2 | BSA={s['total_interface_bsa_960']:.2f} A2"
        print(f"  {spec['entry_key']:26s} ({spec['pdb']} {s['resolution_A']:.2f}A){extra}")

    # Coordinate-completeness-matched control for 6HYC vs 6N1K tetramer & ACT-catalytic interfaces
    common_fl_set = set(common_fl_pos)
    for base_key in ("6HYC_tetramer_interface", "6N1K_tetramer_interface", "6HYC_ACT_cat_intra", "6N1K_ACT_cat_intra"):
        base_spec = dict(next(x for x in STRUCTURES if x["entry_key"] == base_key))
        base_spec["entry_key"] = base_key + "_matched"
        base_spec["group"] = "matched_control"
        base_spec["note"] = f"Coordinate-completeness-matched control on {len(common_fl_pos)} shared P00439 positions (6HYC & 6N1K)"
        s, _, p_rows, _ = collect(base_spec, ref_seq, fl_refs, allowed_uniprot_filter=common_fl_set)
        s["common_cat_pos_n"] = len(common_cat_pos)
        s["common_fl_pos_n"] = len(common_fl_pos)
        summaries.append(s)
        pocket_rows_all.extend(p_rows)
        print(f"  {base_spec['entry_key']:26s} | matched rec_dSASA={s['receptor_delta_sasa_960']:.2f} A2 | BSA={s['total_interface_bsa_960']:.2f} A2")

    # Coordinate-completeness-matched active-site pocket exposure across catalytic states:
    # Define active-site pocket union as P00439 residues with delta_sasa_960 > 1 A2 in 9Z5Z, 9T1O, 4ANP, 1J8U, or 1MMK_TIH
    pk_df = pd.DataFrame(pocket_rows_all)
    pocket_union_keys = ["9Z5Z_A1C05", "9T1O_5OG", "4ANP_3QI", "1J8U_H4B", "1MMK_TIH"]
    union_pos = sorted(
        set(pk_df[(pk_df["entry_key"].isin(pocket_union_keys)) & (pk_df["delta_sasa_960"] > 1.0)]["uniprot_position"].astype(int))
        & set(common_cat_pos)
    )
    print(f"Matched active-site pocket union (delta_sasa_960 > 1 A2 across 9Z5Z/9T1O/4ANP/1J8U/1MMK_TIH, resolved in all 11 PDBs): {len(union_pos)} residues")

    # Compute ligand-ablated free SASA on these exact matched pocket residues across catalytic/full-length structures
    matched_pocket_sasa = {}
    for pid in ("9Z5Z", "9T1O", "4ANP", "6HPO", "1J8U", "1MMK", "1MMT", "1TDW", "1TG2", "6HYC", "6N1K"):
        ch = "D1" if pid == "6HYC" else "A1"
        atoms = extract_chain_atoms(pid, "1", "P00439", restrict_chain=ch, allowed_uniprot=set(common_cat_pos))
        all_xyz = np.stack([a["xyz"] for a in atoms])
        all_r = np.array([RADII[a["element"]] + 1.4 for a in atoms])
        u_set = set(union_pos)
        e_idx = np.array([i for i, a in enumerate(atoms) if a["uniprot"] in u_set], dtype=int)
        res_s = sasa_subset(all_xyz, all_r, e_idx)
        matched_pocket_sasa[pid] = (float(res_s[160].sum()), float(res_s[960].sum()))
    for s in summaries:
        if s["pdb"] in matched_pocket_sasa:
            s["matched_pocket_n_res"] = len(union_pos)
            s["matched_pocket_sasa_160"] = matched_pocket_sasa[s["pdb"]][0]
            s["matched_pocket_sasa_960"] = matched_pocket_sasa[s["pdb"]][1]

    # Within-6HYC IAS (residues 19-33) burial control on H4B (strictly within the same 6HYC structure, not cross-PDB)
    spec_6hyc_h4b = dict(next(x for x in STRUCTURES if x["entry_key"] == "6HYC_tetramer_H4B"))
    spec_6hyc_h4b["entry_key"] = "6HYC_tetramer_H4B_noIAS19_33"
    s_no_ias, _, _, _ = collect(
        spec_6hyc_h4b, ref_seq, fl_refs,
        allowed_uniprot_filter=set(range(1, len(ref_seq) + 1)) - set(range(19, 34)),
    )
    for s in summaries:
        if s["entry_key"] == "6HYC_tetramer_H4B":
            s["within_6hyc_no_ias_burial_pct_960"] = s_no_ias["burial_pct_960"]
            s["within_6hyc_no_ias_delta_sasa_960"] = s_no_ias["delta_sasa_960"]
            s["within_6hyc_ias_shift_pp"] = s["burial_pct_960"] - s_no_ias["burial_pct_960"]
            s["within_6hyc_ias_shift_A2"] = s["delta_sasa_960"] - s_no_ias["delta_sasa_960"]
            print(
                f"Within-6HYC IAS (19-33) ablation on H4B: full={s['burial_pct_960']:.2f}% ({s['delta_sasa_960']:.2f} A2) "
                f"vs sans 19-33={s_no_ias['burial_pct_960']:.2f}% ({s_no_ias['delta_sasa_960']:.2f} A2) -> "
                f"shift={s['within_6hyc_ias_shift_pp']:+.2f} pp ({s['within_6hyc_ias_shift_A2']:+.2f} A2)"
            )

    # Overlay UniProt-verified PAH ClinVar alleles (missense vs truncating) onto every entry's pocket/interface (>1 A2)
    # with exact matched-denominator one-sided hypergeometric enrichment vs full-length PAH (452 aa)
    cv_path = ROOT / "pah_genetic_variants.csv"
    if cv_path.exists():
        gv = pd.read_csv(cv_path, low_memory=False)
        cv_pah = gv[(gv["record"] == "clinvar_variant") & (gv["gene"] == "PAH")].copy()
        cv_pah["uniprot_position"] = pd.to_numeric(cv_pah["uniprot_position"], errors="coerce").astype("Int64")
        pos_all = set(cv_pah["uniprot_position"].dropna().astype(int))
        pos_mis = set(cv_pah[cv_pah["consequence_class"] == "missense"]["uniprot_position"].dropna().astype(int))
        pos_tr = set(cv_pah[cv_pah["consequence_class"] == "truncating"]["uniprot_position"].dropna().astype(int))
        m_len = len(ref_seq)
        print(
            f"ClinVar residue-level baseline (P00439, {m_len} aa): "
            f"missense={len(pos_mis)}/{m_len} ({100*len(pos_mis)/m_len:.1f}%), "
            f"any={len(pos_all)}/{m_len} ({100*len(pos_all)/m_len:.1f}%)"
        )
        for s in summaries:
            sub = pk_df[(pk_df["entry_key"] == s["entry_key"]) & (pk_df["delta_sasa_960"] > 1.0)]
            cpos = set(sub["uniprot_position"].astype(int))
            n_c = len(cpos)
            k_any = len(cpos & pos_all)
            k_mis = len(cpos & pos_mis)
            k_tr = len(cpos & pos_tr)
            s["n_contact_res_gt1A2"] = n_c
            s["n_contact_clinvar_any"] = k_any
            s["n_contact_clinvar_missense"] = k_mis
            s["n_contact_clinvar_truncating"] = k_tr
            s["clinvar_baseline_len"] = m_len
            s["clinvar_baseline_missense_n"] = len(pos_mis)
            s["clinvar_baseline_any_n"] = len(pos_all)
            s["clinvar_missense_pct"] = (100.0 * k_mis / n_c) if n_c > 0 else np.nan
            s["clinvar_any_pct"] = (100.0 * k_any / n_c) if n_c > 0 else np.nan
            s["clinvar_missense_hypergeom_p"] = float(hypergeom.sf(k_mis - 1, m_len, len(pos_mis), n_c)) if n_c > 0 else np.nan
            s["clinvar_any_hypergeom_p"] = float(hypergeom.sf(k_any - 1, m_len, len(pos_all), n_c)) if n_c > 0 else np.nan
            s["contact_positions_gt1A2"] = ",".join(str(x) for x in sorted(cpos))

    # Tolerance-aware 960 vs 160 rank-invariance audit (1.0 pp on ligand burial + explicit per-residue top-10 swap audit)
    sum_df = pd.DataFrame(summaries)
    lig_sub = sum_df[sum_df["sasa_mode"] == "ligand_burial"].copy()
    near_swaps = []
    large_inversions = []
    lig_rows = list(lig_sub.itertuples(index=False))
    n_lig_pairs = len(lig_rows) * (len(lig_rows) - 1) // 2
    for i in range(len(lig_rows)):
        for j in range(i + 1, len(lig_rows)):
            r1, r2 = lig_rows[i], lig_rows[j]
            d960 = r1.burial_pct_960 - r2.burial_pct_960
            d160 = r1.burial_pct_160 - r2.burial_pct_160
            if d960 * d160 < 0:
                gap = max(abs(d960), abs(d160))
                pair = f"{r1.entry_key} ({r1.burial_pct_960:.2f}% vs {r1.burial_pct_160:.2f}%) / {r2.entry_key} ({r2.burial_pct_960:.2f}% vs {r2.burial_pct_160:.2f}%)"
                if gap > 1.0:
                    large_inversions.append(pair)
                else:
                    near_swaps.append(pair)

    # Annotate exact UniProt 3-letter residue symbol dynamically from P00439
    aa1_to_3 = {
        "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys", "Q": "Gln", "E": "Glu",
        "G": "Gly", "H": "His", "I": "Ile", "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe",
        "P": "Pro", "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
    }
    pk_df["uniprot_res_label"] = pk_df["uniprot_position"].apply(lambda p: f"{aa1_to_3[ref_seq[int(p)-1]]}{int(p)}")

    # Explicit per-residue top-10 (union of 960-pt and 160-pt top 10) swap audit across all evaluations
    swap_summary = {}
    all_top10_swaps = []
    for ekey, grp in pk_df.groupby("entry_key"):
        sub = grp.groupby("uniprot_position", as_index=False).agg(
            res=("uniprot_res_label", "first"),
            d960=("delta_sasa_960", "sum"),
            d160=("delta_sasa_160", "sum"),
        )
        sub_pos = sub[(sub["d960"] > 1.0) | (sub["d160"] > 1.0)]
        if len(sub_pos) < 2:
            swap_summary[ekey] = (0, 0.0, "")
            continue
        top_u = set(sub_pos.sort_values("d960", ascending=False).head(10)["uniprot_position"]) | set(
            sub_pos.sort_values("d160", ascending=False).head(10)["uniprot_position"]
        )
        uni = sub_pos[sub_pos["uniprot_position"].isin(top_u)].reset_index(drop=True)
        ev_swaps = []
        for i in range(len(uni)):
            for j in range(i + 1, len(uni)):
                r1, r2 = uni.iloc[i], uni.iloc[j]
                if (r1["d960"] - r2["d960"]) * (r1["d160"] - r2["d160"]) < 0:
                    gap = max(abs(float(r1["d960"] - r2["d960"])), abs(float(r1["d160"] - r2["d160"])))
                    ev_swaps.append((gap, f"{r1['res']}/{r2['res']}({gap:.2f}A2)"))
                    all_top10_swaps.append((ekey, r1["res"], r2["res"], float(r1["d960"]), float(r2["d960"]), float(r1["d160"]), float(r2["d160"]), gap))
        ev_swaps.sort(key=lambda x: -x[0])
        swap_summary[ekey] = (len(ev_swaps), ev_swaps[0][0] if ev_swaps else 0.0, "; ".join(x[1] for x in ev_swaps[:3]))

    sum_df["top10_swap_count"] = sum_df["entry_key"].map(lambda k: swap_summary.get(k, (0, 0.0, ""))[0])
    sum_df["top10_swap_max_A2"] = sum_df["entry_key"].map(lambda k: swap_summary.get(k, (0, 0.0, ""))[1])
    sum_df["top10_swap_top_pairs"] = sum_df["entry_key"].map(lambda k: swap_summary.get(k, (0, 0.0, ""))[2])

    lig_keys = set(lig_sub["entry_key"])
    max_lig_swap = max((x[7] for x in all_top10_swaps if x[0] in lig_keys), default=0.0)
    max_any_swap = max((x[7] for x in all_top10_swaps), default=0.0)
    print(f"\n960 vs 160 sensitivity: max |delta_A2|={sum_df['sasa_sensitivity_A2'].abs().max():.2f} A2, max |burial_pp|={lig_sub['burial_pct_sensitivity'].abs().max():.2f} pp")
    print(f"  Ligand burial ({len(lig_rows)} complexes, {n_lig_pairs} pairs): inversions > 1.0 pp: {len(large_inversions)} | near-tie swaps <= 1.0 pp: {len(near_swaps)}")
    print(f"  Per-residue top-10 swaps: max ligand-complex swap = {max_lig_swap:.2f} A2, max overall swap = {max_any_swap:.2f} A2")
    for sw in sorted(all_top10_swaps, key=lambda x: -x[7])[:6]:
        print(f"    {sw[0]:32s}: {sw[1]} vs {sw[2]} | 960={sw[3]:.2f}/{sw[4]:.2f}, 160={sw[5]:.2f}/{sw[6]:.2f}, gap={sw[7]:.2f} A2")

    sum_df.to_csv(ROOT / "pah_pdb_sasa_summary.csv", index=False, float_format="%.6g")
    pd.DataFrame(atom_rows_all).to_csv(ROOT / "pah_pdb_atom_sasa.csv", index=False, float_format="%.6g")
    pk_df.to_csv(ROOT / "pah_pdb_pocket_residues.csv", index=False, float_format="%.6g")
    print(f"Wrote pah_pdb_sasa_summary.csv ({len(sum_df)} rows), pah_pdb_atom_sasa.csv ({len(atom_rows_all)} rows), pah_pdb_pocket_residues.csv ({len(pk_df)} rows).")


if __name__ == "__main__":
    main()
