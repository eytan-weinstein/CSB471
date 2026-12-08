import json
import MDAnalysis as mda
from MDAnalysis.analysis import align, dssp, rms
import numpy as np
import os
import pandas as pd

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O",
}

def get_chain_ptm(confidence_file_path: str) -> float:
    with open(confidence_file_path, "r", encoding="utf-8") as file:
        confidence_scores = json.load(file)
    return confidence_scores["chain_ptm"][0]

def _pick_single_bb_atoms(ref_u: mda.Universe):
    bb_names = ("N", "CA", "C", "O")
    prot = ref_u.select_atoms("protein")
    selected_atoms = []
    res_keys = []

    for r in prot.residues:
        by_name = {}
        for a in r.atoms:
            if a.name not in bb_names:
                continue
            alt = getattr(a, "altloc", "") or ""
            if a.name not in by_name or alt in ("", "A"):
                by_name[a.name] = a
        if all(nm in by_name for nm in bb_names):
            for nm in bb_names:
                selected_atoms.append(by_name[nm])
            res_keys.append((r.segid, int(r.resid)))

    if not selected_atoms:
        raise ValueError("No complete protein backbone residues found for DSSP.")

    ix = np.array([a.index for a in selected_atoms], dtype=np.intp)
    ag = mda.AtomGroup(ix, ref_u)
    return ag, res_keys


def _build_ss_map(ref_u: mda.Universe) -> dict:
    dssp_ag, res_keys = _pick_single_bb_atoms(ref_u)
    ref_dssp = dssp.DSSP(dssp_ag).run()
    dssp_codes = ref_dssp.results.dssp[0]

    ss_map = {}
    for key, code in zip(res_keys, dssp_codes):
        if code in {"H", "G", "I"}:
            ss_map[key] = "helix"
        elif code in {"E", "B"}:
            ss_map[key] = "strand"
        else:
            ss_map[key] = "coil"
    return ss_map


def _pick_single_ca_atoms(u: mda.Universe) -> dict:
    ca_sel = u.select_atoms("protein and name CA")
    by_key = {}
    for a in ca_sel:
        key = (a.segid, int(a.resid))
        alt = getattr(a, "altloc", "") or ""
        if key not in by_key or alt in ("", "A"):
            by_key[key] = a
    return by_key


def _align_ca_by_sequence(ref_atoms: list, pred_atoms: list):
    """Needleman-Wunsch alignment over C-alpha 1-letter residue sequences."""
    seq_r = [AA3_TO_1.get(a.resname.upper(), "X") for a in ref_atoms]
    seq_p = [AA3_TO_1.get(a.resname.upper(), "X") for a in pred_atoms]
    n, m = len(seq_r), len(seq_p)
    if n == 0 or m == 0:
        return [], []

    match, mismatch, gap = 2.0, -1.0, -1.5
    score = np.zeros((n + 1, m + 1), dtype=np.float64)
    trace = np.zeros((n + 1, m + 1), dtype=np.int8)  # 1=diag, 2=up, 3=left

    for i in range(1, n + 1):
        score[i, 0] = i * gap
        trace[i, 0] = 2
    for j in range(1, m + 1):
        score[0, j] = j * gap
        trace[0, j] = 3

    for i in range(1, n + 1):
        rr = seq_r[i - 1]
        for j in range(1, m + 1):
            pp = seq_p[j - 1]
            s_diag = score[i - 1, j - 1] + (
                match if (rr == pp and rr != "X") else mismatch
            )
            s_up = score[i - 1, j] + gap
            s_left = score[i, j - 1] + gap
            best = max(s_diag, s_up, s_left)
            score[i, j] = best
            if best == s_diag:
                trace[i, j] = 1
            elif best == s_up:
                trace[i, j] = 2
            else:
                trace[i, j] = 3

    pairs_r, pairs_p = [], []
    i, j = n, m
    while i > 0 and j > 0:
        t = trace[i, j]
        if t == 1:
            pairs_r.append(ref_atoms[i - 1])
            pairs_p.append(pred_atoms[j - 1])
            i -= 1
            j -= 1
        elif t == 2:
            i -= 1
        else:
            j -= 1

    pairs_r.reverse()
    pairs_p.reverse()
    return pairs_r, pairs_p


def _ca_rmsd_coverage(
    pred_coords: np.ndarray,
    ref_coords: np.ndarray,
    coverage: float = 0.95,
    max_iter: int = 50,
) -> float:
    """Compute C-alpha RMSD over the closest `coverage` fraction of residues."""
    n_total = len(ref_coords)
    n_keep = max(3, int(np.floor(coverage * n_total)))
    if n_total < 3 or n_keep > n_total:
        return np.nan

    keep_idx = np.arange(n_total)
    for _ in range(max_iter):
        p_sub = pred_coords[keep_idx]
        r_sub = ref_coords[keep_idx]
        p_mean = p_sub.mean(axis=0)
        r_mean = r_sub.mean(axis=0)
        rot, _ = align.rotation_matrix(p_sub - p_mean, r_sub - r_mean)
        aligned_all = (pred_coords - p_mean) @ rot.T + r_mean

        dists = np.linalg.norm(aligned_all - ref_coords, axis=1)
        new_keep = np.sort(np.argsort(dists)[:n_keep])
        if np.array_equal(new_keep, keep_idx):
            keep_idx = new_keep
            break
        keep_idx = new_keep

    p_sub = pred_coords[keep_idx]
    r_sub = ref_coords[keep_idx]
    p_mean = p_sub.mean(axis=0)
    r_mean = r_sub.mean(axis=0)
    rot, _ = align.rotation_matrix(p_sub - p_mean, r_sub - r_mean)
    final_p = (p_sub - p_mean) @ rot.T + r_mean
    return float(rms.rmsd(final_p, r_sub, superposition=False))


def compare_af3_to_pdb_cif(
    pdb_cif_path: str,
    af3_cif_path: str,
    ss_frame: str = "global",
) -> dict:
    ref_u = mda.Universe(pdb_cif_path)
    pred_u = mda.Universe(af3_cif_path)

    ss_map = _build_ss_map(ref_u)

    ref_by_key = _pick_single_ca_atoms(ref_u)
    pred_by_key = _pick_single_ca_atoms(pred_u)

    common_keys = sorted(set(ref_by_key.keys()) & set(pred_by_key.keys()))
    if len(common_keys) >= 3:
        ref_atoms = [ref_by_key[k] for k in common_keys]
        pred_atoms = [pred_by_key[k] for k in common_keys]
        ref_lookup_keys = common_keys
    else:
        ref_by_id = {k[1]: v for k, v in ref_by_key.items()}
        pred_by_id = {k[1]: v for k, v in pred_by_key.items()}
        common_ids = sorted(set(ref_by_id.keys()) & set(pred_by_id.keys()))
        if len(common_ids) >= 3:
            ref_atoms = [ref_by_id[i] for i in common_ids]
            pred_atoms = [pred_by_id[i] for i in common_ids]
            ref_lookup_keys = [
                next(k for k in ref_by_key if k[1] == i) for i in common_ids
            ]
        else:
            ref_list = list(ref_by_key.values())
            pred_list = list(pred_by_key.values())
            ref_atoms, pred_atoms = _align_ca_by_sequence(ref_list, pred_list)
            ref_lookup_keys = [(a.segid, int(a.resid)) for a in ref_atoms]

    if len(ref_atoms) < 3:
        raise ValueError(
            f"Fewer than 3 shared C-alpha residues found "
            f"(ref CA: {len(ref_by_key)}, pred CA: {len(pred_by_key)})."
        )

    ref_ix = np.array([a.index for a in ref_atoms], dtype=np.intp)
    pred_ix = np.array([a.index for a in pred_atoms], dtype=np.intp)
    ref_ag = mda.AtomGroup(ref_ix, ref_u)
    pred_ag = mda.AtomGroup(pred_ix, pred_u)

    ref_coords = ref_ag.positions.copy()
    pred_coords = pred_ag.positions.copy()

    align.alignto(pred_ag, ref_ag)
    pred_aligned = pred_ag.positions.copy()

    all_pair_rmsd = float(
        rms.rmsd(pred_aligned, ref_coords, superposition=False)
    )
    ca_rmsd_95 = _ca_rmsd_coverage(pred_coords, ref_coords, coverage=0.95)

    by_ss = {}
    for category in ("helix", "strand", "coil"):
        idx = [
            i for i, k in enumerate(ref_lookup_keys) if ss_map.get(k) == category
        ]
        if not idx:
            by_ss[category] = {"frac": 0.0, "rmsd": 0.0}
            continue

        p_sub = pred_aligned[idx] if ss_frame == "global" else pred_coords[idx]
        r_sub = ref_coords[idx]
        superpose_flag = False if ss_frame == "global" else (len(idx) >= 3)

        val = (
            float(rms.rmsd(p_sub, r_sub, superposition=superpose_flag))
            if (ss_frame == "global" or len(idx) >= 3)
            else np.nan
        )
        by_ss[category] = {"frac": len(idx) / len(ref_atoms), "rmsd": val}

    return {
        "all_pair_ca_rmsd": all_pair_rmsd,
        "ca_rmsd_95": ca_rmsd_95,
        "by_dssp_ss": by_ss,
    }


if __name__ == "__main__":
    AF_runs = pd.read_csv("AF3_runs.csv")
    performance_data = {}
    for _, row in AF_runs.iterrows():
        result = {}
        pdb_cif_path = os.path.join("output_files", row["PDB file"])
        af3_cif_path = os.path.join("output_files", row["WT fold"])
        af3_cif_control_path = os.path.join("output_files", row["scrambled fold"])

        # AlphaFold run results
        run = compare_af3_to_pdb_cif(pdb_cif_path, af3_cif_path)
        result['RMSD'] = run['all_pair_ca_rmsd']
        result['RMSD_95'] = run['ca_rmsd_95']
        result['helix_fraction'] = run['by_dssp_ss']['helix']['frac']
        result['helix_RMSD'] = run['by_dssp_ss']['helix']['rmsd']
        result['strand_fraction'] = run['by_dssp_ss']['strand']['frac']
        result['strand_RMSD'] = run['by_dssp_ss']['strand']['rmsd']
        result['coil_fraction'] = run['by_dssp_ss']['coil']['frac']
        result['coil_RMSD'] = run['by_dssp_ss']['coil']['rmsd']
        result['chain_ptm'] = get_chain_ptm(os.path.join("output_files", row["WT confidence file"]))

        # AlphaFold control results
        control_run = compare_af3_to_pdb_cif(pdb_cif_path, af3_cif_control_path)
        result['control_RMSD'] = control_run['all_pair_ca_rmsd']
        result['control_RMSD_95'] = control_run['ca_rmsd_95']
        result['control_chain_ptm'] = get_chain_ptm(os.path.join("output_files", row["scrambled confidence file"]))

        performance_data[row["PDB ID"]] = result
        with open("performance_data.json", "w", encoding="utf-8") as file:
            json.dump(performance_data, file, indent=4)