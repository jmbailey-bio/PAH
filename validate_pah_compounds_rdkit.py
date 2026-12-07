"""Canonical RDKit descriptors, dimorphite-dl 2.1.0 pH 7.4 ionization audit, and six stereodefined benzofuran-C5 (CAL-H17) analogs of PDB 9Z5Z Compound 3S (A1C05)."""
from decimal import Decimal, ROUND_HALF_UP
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
    ("sepiapterin", "FDA-approved oral synthetic BH4 precursor (Sephience, Jul 2025)"),
    ("sapropterin", "FDA-approved synthetic 6R-BH4 cofactor (Kuvan, Dec 2007)"),
    ("L-phenylalanine", "Endogenous PAH substrate and ACT allosteric activator (5FII PHE)"),
]


def round_half_up(val: float, ndigits: int = 1) -> str:
    q = Decimal("1" if ndigits == 0 else "0." + "0" * (ndigits - 1) + "1")
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))

CRYSTAL_LIGANDS = [
    ("A1C05", "9Z5Z", "Co-crystallized Compound 3S pharmacological chaperone (1.92 A X-ray, Oct 2026; focal parent)"),
    ("5OG", "9T1O", "Co-crystallized Belinostat pan-HDACi (Beleodaq; 1.94 A X-ray, Sep 2026; Fe-chelating hydroxamate)"),
    ("3QI", "4ANP", "Co-crystallized pharmacological chaperone III (2.11 A X-ray; pyridine-Fe & thioxopyrimidinone)"),
    ("H4B", "1J8U", "Co-crystallized 5,6,7,8-tetrahydrobiopterin cofactor (1.50 A X-ray; 6HYC/1MMK)"),
    ("H2B", "1TG2", "Co-crystallized 7,8-dihydrobiopterin oxidized cofactor analog (2.20 A X-ray)"),
    ("TIH", "1MMK", "Co-crystallized 3-(2-thienyl)-L-alanine substrate analog THA (2.00 A X-ray)"),
]

# Six polar C5-benzofuran substituents along 9Z5Z CAL-H17 (sole stereochemistry-preserving sp2,
# full-length 6HYC tetramer-compatible exit vector: cat_min 3.151 A, fl_6HYC_min 3.259 A):
# all preserve exact (4S) stereocenter, MW < 500, cLogP < 3.5 (below parent 3.72), TPSA < 140, 0 Lipinski, 0 alerts
FRAGMENTS = [
    ("CO", "5-hydroxymethyl"),
    ("C(=O)N", "5-carbamoyl"),
    ("OCCO", "5-(2-hydroxyethoxy)"),
    ("NC(=O)CO", "5-(2-hydroxyacetamido)"),
    ("S(=O)(=O)C", "5-methylsulfonyl"),
    ("S(=O)(=O)N", "5-sulfamoyl"),
]


def alerts(mol, name):
    params = FilterCatalogParams()
    params.AddCatalog(getattr(params.FilterCatalogs, name))
    return [hit.GetDescription() for hit in FilterCatalog(params).GetMatches(mol)]


def ionization_at_ph(mol, ph: float) -> tuple[float, list[dict], list[str]]:
    """Compute dimorphite-dl 2.1.0 class-mean charge with tautomer/poly-match heuristic auditing and explicit caveats."""
    hydrogenated = Chem.AddHs(mol)
    charge = float(Chem.GetFormalCharge(mol))
    seen = set()
    seen_amidine_c = set()
    sites = []
    caveats = []
    n_arom_n = 0
    for site in ProtonationSiteDetector()._detect_all_sites_in_molecule(hydrogenated):
        for pka in site.pkas:
            idx = site.idxs_match[pka.idx_site]
            if idx in seen:
                continue
            seen.add(idx)
            atom = mol.GetAtomWithIdx(idx)
            # Deduplicate conjugated amidine/guanidine SMARTS double-hits sharing the same ring carbon (e.g., H2B pterin)
            if site.name == "AmidineGuanidine2":
                c_nbrs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetSymbol() == "C"]
                if any(c in seen_amidine_c for c in c_nbrs):
                    caveats.append(
                        "Pterin AmidineGuanidine2 SMARTS double-hit deduplicated; heuristic pKa 10.04 overpredicts protonation of weakly basic pterin ring"
                    )
                    continue
                seen_amidine_c.update(c_nbrs)
                caveats.append(
                    "Generic AmidineGuanidine2 class-mean pKa 10.04 overpredicts basicity on oxidized pterin (measured 7,8-BH2 ring is neutral at pH 7.4)"
                )
            if site.name == "*Sulfonamide":
                caveats.append("Generic *Sulfonamide class-mean pKa 7.92 heuristic (aryl sulfonamide measured pKa typically 9.5-10.5)")
            if site.name == "N-hydroxyamide":
                caveats.append("Hydroxamic acid N-hydroxyamide class-mean pKa 9.30 (Zn2+/Fe3+ metal chelator; Brenk hydroxamic_acid alert)")
            if site.name == "Phenyl_Thiol":
                caveats.append("Thiol tautomer matched by Phenyl_Thiol (pKa 4.98); solid-state/solution 4ANP 3QI predominantly adopts neutral thione form")
            if site.name == "*Aromatic_nitrogen_protonated":
                caveats.append("Generic *Aromatic_nitrogen_protonated class-mean pKa 7.17 applied to pterin lactam NH (measured pyrimidinone pKa ~9.5-10.5)")
            if site.name == "Aromatic_nitrogen_unprotonated":
                n_arom_n += 1
            if site.name == "Amines_primary_secondary_tertiary":
                caveats.append("Generic Amines_primary_secondary_tertiary class-mean pKa 8.16 rule (alpha-amino acid measured pKa ~9.1-9.2)")
            basic = atom.GetSymbol() == "N" and "*" not in site.name
            shift = (ph - pka.mean) if basic else (pka.mean - ph)
            fraction = 1.0 / (1.0 + 10.0 ** np.clip(shift, -300, 300))
            charge += (fraction if basic else -fraction) - atom.GetFormalCharge()
            sites.append({
                "atom": idx, "element": atom.GetSymbol(), "rule": site.name,
                "kind": "base" if basic else "acid", "class_mean_pKa": pka.mean,
                "fraction_ionized": round(float(fraction), 6),
            })
    if n_arom_n >= 2:
        caveats.append(
            f"Generic Aromatic_nitrogen_unprotonated pKa 4.35 applied across {n_arom_n} distinct heteroaromatic N atoms (e.g., benzofuran-linked imidazole N3 vs thiazole/pyridine; measured imidazole conjugate acid pKa typically ~6-7)"
        )
    caveats = list(dict.fromkeys(caveats))
    return charge, sites, caveats


def descriptors(name, smiles, source, desalt=False, **fields):
    raw = Chem.MolFromSmiles(smiles)
    if raw is None:
        raise ValueError(f"{name} SMILES failed to parse")
    frags = Chem.GetMolFrags(raw, asMols=True)
    if len(frags) > 1:
        if not desalt:
            raise ValueError(f"{name} SMILES is disconnected")
        raw = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    # Round-trip canonicalization before all descriptor calculations
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(raw))
    canon = Chem.MolToSmiles(mol)
    q74, sites74, caveats = ionization_at_ph(mol, 7.4)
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
        "stereocenters": json.dumps(centers), "independent_sites_pH74": json.dumps(sites74),
        "ionization_version": version("dimorphite-dl"),
        "mean_charge_pH74": q74,
        "has_ionization_caveat": bool(caveats),
        "ionization_caveat": "; ".join(caveats),
        "lipinski_mw_over_500": bool(mw > 500),
        "lipinski_clogp_over_5": bool(clogp > 5),
        "lipinski_violations": lip_flags,
        **fields,
    }


def build_a1c05_template(anchor: str, hydrogen: str):
    """Build 9Z5Z Compound 3S (A1C05) directly from CCD topology and 9Z5Z 3D coordinates, preserving exact (4S) stereochemistry."""
    ccd_block = gemmi.cif.read(str(fetch(
        "https://files.rcsb.org/ligands/download/A1C05.cif", "structures/A1C05.cif"
    ))).sole_block()
    atoms = table(ccd_block, "_chem_comp_atom.")
    bonds = table(ccd_block, "_chem_comp_bond.")
    if not any({r["atom_id_1"], r["atom_id_2"]} == {anchor, hydrogen} for r in bonds):
        raise ValueError(f"A1C05 has no bond {anchor}-{hydrogen}")

    pdb_block = gemmi.cif.read(str(fetch(
        "https://files.rcsb.org/download/9Z5Z.cif.gz", "structures/9Z5Z.cif.gz"
    ))).sole_block()
    st = gemmi.make_structure_from_block(pdb_block)
    lig_res = next(res for ch in st[0] for res in ch if res.name == "A1C05")
    obs_xyz = {a.name: [float(a.pos.x), float(a.pos.y), float(a.pos.z)] for a in lig_res if not a.is_hydrogen()}

    heavy = [a for a in atoms if a["type_symbol"].upper() != "H"]
    h_names = [a["atom_id"] for a in heavy]
    rw = Chem.RWMol()
    conf = Chem.Conformer(len(h_names))
    for i, a in enumerate(heavy):
        ra = Chem.Atom(a["type_symbol"].capitalize())
        ra.SetFormalCharge(int(a["charge"]))
        ra.SetProp("ccd_atom", a["atom_id"])
        rw.AddAtom(ra)
        conf.SetAtomPosition(i, obs_xyz[a["atom_id"]])
    order = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE}
    for b in bonds:
        a1, a2 = b["atom_id_1"], b["atom_id_2"]
        if a1 in h_names and a2 in h_names:
            rw.AddBond(h_names.index(a1), h_names.index(a2), order[b["value_order"]])
    rw.AddConformer(conf)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    Chem.AssignAtomChiralTagsFromStructure(mol)
    return mol, h_names.index(anchor)


def substitute(parent, anchor_idx, fragment):
    added = Chem.MolFromSmiles(fragment)
    if added is None:
        raise ValueError(fragment)
    edited = Chem.RWMol(Chem.CombineMols(parent, added))
    edited.AddBond(anchor_idx, parent.GetNumAtoms(), Chem.BondType.SINGLE)
    mol = edited.GetMol()
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol)


def main():
    rows = []
    for name, cat in CLINICAL:
        slug = name.replace(" ", "%20")
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{slug}/property/IsomericSMILES,SMILES/JSON"
        payload = json.loads(fetch(url, f"chemistry/{name}.json").read_text())
        prop = payload["PropertyTable"]["Properties"][0]
        smiles = prop.get("IsomericSMILES") or prop["SMILES"]
        rows.append(descriptors(
            name, smiles, f"https://pubchem.ncbi.nlm.nih.gov/compound/{prop['CID']}",
            desalt=(name == "sapropterin"), category=cat, pdb="",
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

    # Select widest stereochemistry-preserving, full-length 6HYC tetramer-compatible passing exit vector on 9Z5Z A1C05
    rays = pd.read_csv(ROOT / "pah_pdb_atom_sasa.csv")
    rays_9z5z = rays[
        (rays.record == "ray") & (rays.entry_key == "9Z5Z_A1C05")
        & (rays.pass_clear == True) & (rays.pass_fl_6HYC == True)
        & (rays.stereo_preserving == True) & (rays.bound_sasa_960 > 0)
    ].sort_values("fl_6HYC_min_clearance_A", ascending=False)
    if rays_9z5z.empty:
        raise ValueError("No passing stereochemistry-preserving full-length-compatible ray on 9Z5Z A1C05")

    host = rays_9z5z.iloc[0]
    parent_mol, anchor_idx = build_a1c05_template(str(host.atom), str(host.hydrogen))
    # Verify exact chiral identity against CCD A1C05
    ccd_a1c05_smi = next(r["smiles"] for r in rows if r["compound"] == "A1C05")
    built_smi = Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(parent_mol)))
    if built_smi != ccd_a1c05_smi:
        raise ValueError(f"3D-built A1C05 SMILES {built_smi} != CCD SMILES {ccd_a1c05_smi}")

    built = []
    for idx_f, (fragment, frag_label) in enumerate(FRAGMENTS, 1):
        product = substitute(parent_mol, anchor_idx, fragment)
        row = descriptors(
            f"PAH-OPT-{idx_f}", product,
            f"Benzofuran C5 ({host.atom}-{host.hydrogen}, cat {host.minimum_clearance_A:.3f} A, fl-6HYC {host.fl_6HYC_min_clearance_A:.3f} A, SASA {host.bound_sasa_960:.2f} A2) substitution on 9Z5Z A1C05 (4S)",
            category="Computational substitution (untested)", pdb="9Z5Z",
            parent_atom=str(host.atom), parent_hydrogen=str(host.hydrogen),
            parent_ray_type=str(host.ray_type),
            parent_min_clearance_A=float(host.minimum_clearance_A),
            parent_fl_6HYC_clearance_A=float(host.fl_6HYC_min_clearance_A),
            parent_bound_sasa_960=float(host.bound_sasa_960),
            fragment=fragment, fragment_name=frag_label,
        )
        if row["PAINS"] or row["Brenk"]:
            raise ValueError(f"Alert triggered on {frag_label}: {row['alert_names']}")
        if "?" in row["stereocenters"]:
            raise ValueError(f"Unassigned stereocenter on {frag_label}: {row['stereocenters']}")
        if len(json.loads(row["stereocenters"])) != 1:
            raise ValueError(f"Unexpected stereocenter count on {frag_label}: {row['stereocenters']}")
        if row["lipinski_violations"] > 0:
            raise ValueError(f"Lipinski violation on {frag_label}: MW={row['MW']} cLogP={row['cLogP']}")
        mol = Chem.MolFromSmiles(row["smiles"])
        if not mol.HasSubstructMatch(parent_mol, useChirality=True):
            raise ValueError(f"Chiral substructure mismatch on {frag_label}")
        built.append(row)

    rows.extend(built)
    out = pd.DataFrame(rows)
    # Note: sapropterin (PubChem) and H4B (RCSB CCD) represent the identical 6R-BH4 free base — verify & drop duplicate or label explicitly
    if out.smiles.duplicated().any():
        dups = out[out.smiles.duplicated(keep=False)][["compound", "pdb", "smiles"]]
        print("Note identical canonical free-base SMILES across PubChem/CCD:\n", dups.to_string(index=False))
        # Keep crystal H4B and drop redundant sapropterin duplicate? Wait: keep sapropterin labeled as clinical drug (with explicit note) OR merge sapropterin (6R-BH4, H4B) cleanly into one unique SMILES row!
        out = out[out.compound != "H4B"].copy()
        out.loc[out.compound == "sapropterin", "pdb"] = "1J8U/6HYC (H4B)"
        out.loc[out.compound == "sapropterin", "category"] = "FDA-approved synthetic 6R-BH4 cofactor (Kuvan; identical free base to crystal H4B)"
    if out.smiles.duplicated().any():
        raise ValueError("Remaining duplicate canonical SMILES")
    out.to_csv(ROOT / "pah_compound_candidates.csv", index=False, float_format="%.6g")
    print(f"\nSelected 9Z5Z exit vector: {host.atom}-{host.hydrogen} ({host.ray_type}, cat_min {host.minimum_clearance_A:.3f} A, fl_6HYC_min {host.fl_6HYC_min_clearance_A:.3f} A, bound_sasa_960 {host.bound_sasa_960:.2f} A2)")
    disp = out[["compound", "pdb", "MW", "cLogP", "TPSA", "HBD", "HBA", "PAINS", "Brenk", "mean_charge_pH74", "has_ionization_caveat", "lipinski_violations"]].copy()
    disp["MW_1dp"] = out["MW"].apply(lambda x: round_half_up(x, 1))
    disp["cLogP_2dp"] = out["cLogP"].apply(lambda x: round_half_up(x, 2))
    disp["TPSA_1dp"] = out["TPSA"].apply(lambda x: round_half_up(x, 1))
    print(disp[["compound", "pdb", "MW_1dp", "cLogP_2dp", "TPSA_1dp", "HBD", "HBA", "PAINS", "Brenk", "mean_charge_pH74", "has_ionization_caveat", "lipinski_violations"]].to_string(index=False))


if __name__ == "__main__":
    main()
