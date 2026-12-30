"""Z-memory detector and joint logical signatures for the two bicycle circuits."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import stim


@dataclass
class DEMData:
    """Compact matrix representation of a Stim DetectorErrorModel."""

    name: str
    num_detectors: int
    num_observables: int
    num_mechanisms: int
    probs: np.ndarray  # shape (num_mechanisms,)
    llrs: np.ndarray  # shape (num_mechanisms,), log((1-p)/p)
    mech_dets: List[Tuple[int, ...]]  # detector indices per mechanism
    mech_obs: np.ndarray  # uint64 bitmask
    obs_matrix: np.ndarray  # shape (num_observables, num_mechanisms), uint8
    det_mechs: List[Tuple[int, ...]]  # incident mechanism indices per detector
    H_csc: sp.csc_matrix  # (num_detectors, num_mechanisms) uint8
    circuit: stim.Circuit
    dem: stim.DetectorErrorModel
    # Purely logical atoms are independent of the visible decoding matrix.
    silent_probs: dict[tuple[int, ...], float] = field(default_factory=dict)

def gf2_rref(mat: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """Reduced row echelon form over GF(2)."""
    A = (mat.copy() & 1).astype(np.uint8)
    m, n = A.shape
    pivots: List[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = -1
        for i in range(r, m):
            if A[i, c]:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        # Eliminate all other rows
        rows = np.nonzero(A[:, c])[0]
        for i in rows:
            if i != r:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
    return A, pivots

def gf2_nullspace(mat: np.ndarray) -> np.ndarray:
    """Return a basis for the right nullspace {x : mat @ x = 0 (mod 2)} as rows."""
    A, pivots = gf2_rref(mat)
    n = A.shape[1]
    piv_set = set(pivots)
    free_cols = [c for c in range(n) if c not in piv_set]
    basis = np.zeros((len(free_cols), n), dtype=np.uint8)
    for idx, fc in enumerate(free_cols):
        basis[idx, fc] = 1
        for r, pc in enumerate(pivots):
            if A[r, fc]:
                basis[idx, pc] = 1
    return basis

def css_logical_z_basis(HX: np.ndarray, HZ: np.ndarray) -> np.ndarray:
    """Compute a basis of logical Z operators: ker(HX) / rowspace(HZ)."""
    ker_hx = gf2_nullspace(HX)
    # Reduce HZ rows to echelon form to test independence modulo rowspace(HZ)
    hz_rref, hz_pivs = gf2_rref(HZ)
    basis_rows = [hz_rref[r].copy() for r in range(len(hz_pivs))]
    pivs = list(hz_pivs)

    logicals: List[np.ndarray] = []
    for vec in ker_hx:
        v = vec.copy()
        for row, pcol in zip(basis_rows, pivs):
            if v[pcol]:
                v ^= row
        nz = np.nonzero(v)[0]
        if len(nz) > 0:
            logicals.append(vec.copy())
            pcol = int(nz[0])
            basis_rows.append(v)
            pivs.append(pcol)
    return np.array(logicals, dtype=np.uint8)

def _apply_noisy_cnot_layer(
    circ: stim.Circuit,
    pairs: Sequence[Tuple[int, int]],
    all_active_qubits: Sequence[int],
    p: float,
) -> None:
    """Apply CNOT layer with 2-qubit depolarizing noise + 1-qubit idle noise."""
    busy = set()
    flat: List[int] = []
    for c, t in pairs:
        assert c not in busy and t not in busy, f"Collision on qubit {c} or {t}"
        busy.add(c)
        busy.add(t)
        flat.extend([c, t])
    if flat:
        circ.append("CX", flat)
        if p > 0:
            circ.append("DEPOLARIZE2", flat, p)
    idle = [q for q in all_active_qubits if q not in busy]
    if idle and p > 0:
        circ.append("DEPOLARIZE1", idle, p)

def bb_matrices(ell: int) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """Table 3 BB72/BB144 checks and permutation terms for m=6."""
    if ell not in (6, 12):
        raise ValueError("Expected the BB72 or BB144 lattice")
    m = 6
    S_ell = np.roll(np.eye(ell, dtype=np.uint8), 1, axis=1)
    S_m = np.roll(np.eye(m, dtype=np.uint8), 1, axis=1)
    x = np.kron(S_ell, np.eye(m, dtype=np.uint8)).astype(np.uint8)
    y = np.kron(np.eye(ell, dtype=np.uint8), S_m).astype(np.uint8)

    x2 = (x @ x) & 1
    x3 = (x2 @ x) & 1
    y2 = (y @ y) & 1
    y3 = (y2 @ y) & 1

    A_terms = [x3, y, y2]  # A1, A2, A3
    B_terms = [y3, x, x2]  # B1, B2, B3
    A = (A_terms[0] ^ A_terms[1] ^ A_terms[2]) & 1
    B = (B_terms[0] ^ B_terms[1] ^ B_terms[2]) & 1
    HX = np.hstack([A, B])
    HZ = np.hstack([B.T, A.T])
    assert np.all(((HX @ HZ.T) & 1) == 0)
    return HX, HZ, A_terms, B_terms

def _perm_pairs(
    mat: np.ndarray, row_offset: int, col_offset: int, row_is_control: bool
) -> List[Tuple[int, int]]:
    """Convert permutation matrix mat (rows x cols) into (control, target) pairs."""
    pairs: List[Tuple[int, int]] = []
    rs, cs = np.nonzero(mat)
    for r, c in zip(rs, cs):
        rq = row_offset + int(r)
        cq = col_offset + int(c)
        if row_is_control:
            pairs.append((rq, cq))
        else:
            pairs.append((cq, rq))
    return pairs

def bb_memory_circuit(ell: int, rounds: int, p: float, z_detectors_only: bool = True) -> stim.Circuit:
    """Seven CNOT layers per measurement round on the 6x6 or 12x6 BB lattice."""
    HX, HZ, A_terms, B_terms = bb_matrices(ell)
    logicals_z = css_logical_z_basis(HX, HZ)
    n_half, n_data = HX.shape
    assert logicals_z.shape == (12, n_data)

    L_off, R_off, X_off, Z_off = 0, n_half, n_data, n_data + n_half
    data_q = list(range(n_data))
    x_anc = list(range(X_off, X_off + n_half))
    z_anc = list(range(Z_off, Z_off + n_half))
    all_q = list(range(2 * n_data))

    # Bravyi et al. exact depth-7 commuting CNOT schedule:
    # Layer 1: Z on R (A1^T)
    # Layer 2: Z on R (A3^T), X on L (A2)
    # Layer 3: Z on L (B1^T), X on R (B2)
    # Layer 4: Z on L (B2^T), X on R (B1)
    # Layer 5: Z on L (B3^T), X on R (B3)
    # Layer 6: Z on R (A2^T), X on L (A1)
    # Layer 7: X on L (A3)
    A1, A2, A3 = A_terms
    B1, B2, B3 = B_terms

    layers = [
        _perm_pairs(A1.T, Z_off, R_off, row_is_control=False),
        _perm_pairs(A3.T, Z_off, R_off, row_is_control=False)
        + _perm_pairs(A2, X_off, L_off, row_is_control=True),
        _perm_pairs(B1.T, Z_off, L_off, row_is_control=False)
        + _perm_pairs(B2, X_off, R_off, row_is_control=True),
        _perm_pairs(B2.T, Z_off, L_off, row_is_control=False)
        + _perm_pairs(B1, X_off, R_off, row_is_control=True),
        _perm_pairs(B3.T, Z_off, L_off, row_is_control=False)
        + _perm_pairs(B3, X_off, R_off, row_is_control=True),
        _perm_pairs(A2.T, Z_off, R_off, row_is_control=False)
        + _perm_pairs(A1, X_off, L_off, row_is_control=True),
        _perm_pairs(A3, X_off, L_off, row_is_control=True),
    ]

    circ = stim.Circuit()
    # Initialize all data in |0> (Z-memory)
    circ.append("R", data_q)
    if p > 0:
        circ.append("X_ERROR", data_q, p)

    # Track measurement indices
    # Measure the X ancillas first and the Z ancillas second.
    for rnd in range(rounds):
        circ.append("RX", x_anc)
        circ.append("R", z_anc)
        if p > 0:
            circ.append("Z_ERROR", x_anc, p)
            circ.append("X_ERROR", z_anc, p)
            circ.append("DEPOLARIZE1", data_q, p)

        for layer in layers:
            _apply_noisy_cnot_layer(circ, layer, all_q, p)

        if p > 0:
            circ.append("Z_ERROR", x_anc, p)
            circ.append("X_ERROR", z_anc, p)
        circ.append("MX", x_anc)
        circ.append("M", z_anc)

        # Detectors:
        # In round 0: Z checks are deterministic (compare against 0). X checks are random.
        # In round >= 1: both X checks and Z checks compare against previous round.
        if rnd == 0:
            for i in range(n_half):
                # Z ancilla i is at rec[-(n_half - i)]
                circ.append("DETECTOR", [stim.target_rec(-(n_half - i))])
        else:
            if not z_detectors_only:
                # X ancilla i: current at rec[-(2*n_half - i)], prev at rec[-(4*n_half - i)]
                for i in range(n_half):
                    circ.append(
                        "DETECTOR",
                        [
                            stim.target_rec(-(2 * n_half - i)),
                            stim.target_rec(-(4 * n_half - i)),
                        ],
                    )
            # Z ancilla i: current at rec[-(n_half - i)], prev at rec[-(3*n_half - i)]
            for i in range(n_half):
                circ.append(
                    "DETECTOR",
                    [
                        stim.target_rec(-(n_half - i)),
                        stim.target_rec(-(3 * n_half - i)),
                    ],
                )

    # Final Z measurement of the data
    if p > 0:
        circ.append("X_ERROR", data_q, p)
    circ.append("M", data_q)

    # Final Z-check detectors comparing data parities to last round's Z ancillas
    for i in range(n_half):
        targets = [stim.target_rec(-(n_data + n_half - i))]
        for q in np.nonzero(HZ[i])[0]:
            targets.append(stim.target_rec(-(n_data - int(q))))
        circ.append("DETECTOR", targets)

    # Logical Z observables
    for k_idx in range(logicals_z.shape[0]):
        targets = [
            stim.target_rec(-(n_data - int(q))) for q in np.nonzero(logicals_z[k_idx])[0]
        ]
        circ.append("OBSERVABLE_INCLUDE", targets, k_idx)

    return circ

def dem_to_data(
    name: str, circuit: stim.Circuit, decompose_errors: bool = False
) -> DEMData:
    """Compile Stim circuit into merged DEMData.

    When decompose_errors=True, error components separated by '^' are split into
    independent graphlike mechanisms (standard for surface-code MWPM / matching).
    """
    dem = circuit.detector_error_model(
        decompose_errors=decompose_errors,
        ignore_decomposition_failures=True,
    )
    flat_dem = dem.flattened()

    merged: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], float] = {}
    for inst in flat_dem:
        if inst.type != "error":
            continue
        prob = float(inst.args_copy()[0])
        if prob <= 0.0:
            continue
        # Split on '^' separator when decompose_errors=True
        chunks: List[List[stim.DemTarget]] = [[]]
        for t in inst.targets_copy():
            if decompose_errors and t.is_separator():
                chunks.append([])
            else:
                chunks[-1].append(t)

        for chunk in chunks:
            det_set = set()
            obs_set = set()
            for t in chunk:
                if t.is_relative_detector_id():
                    det_set.symmetric_difference_update((int(t.val),))
                elif t.is_logical_observable_id():
                    obs_set.symmetric_difference_update((int(t.val),))
            if not det_set and not obs_set:
                continue
            key = (tuple(sorted(det_set)), tuple(sorted(obs_set)))
            if key in merged:
                p0 = merged[key]
                merged[key] = p0 * (1.0 - prob) + prob * (1.0 - p0)
            else:
                merged[key] = prob

    items = sorted(
        [(k, v) for k, v in merged.items() if len(k[0]) > 0],
        key=lambda kv: (kv[0][0], kv[0][1]),
    )
    num_det = flat_dem.num_detectors
    num_obs = flat_dem.num_observables
    num_mech = len(items)

    probs = np.empty(num_mech, dtype=np.float64)
    mech_dets: List[Tuple[int, ...]] = []
    mech_obs = np.zeros(num_mech, dtype=np.uint64)
    obs_matrix = np.zeros((num_obs, num_mech), dtype=np.uint8)
    det_mechs_tmp: List[List[int]] = [[] for _ in range(num_det)]
    rows_sp: List[int] = []
    cols_sp: List[int] = []

    for idx, ((d_tup, o_tup), prob) in enumerate(items):
        probs[idx] = prob
        mech_dets.append(d_tup)
        mask = 0
        for o in o_tup:
            mask |= 1 << o
            obs_matrix[o, idx] = 1
        mech_obs[idx] = mask
        for d in d_tup:
            det_mechs_tmp[d].append(idx)
            rows_sp.append(d)
            cols_sp.append(idx)

    llrs = np.log((1.0 - probs) / probs)
    det_mechs = [tuple(lst) for lst in det_mechs_tmp]
    H_csc = sp.csc_matrix(
        (np.ones(len(rows_sp), dtype=np.uint8), (rows_sp, cols_sp)),
        shape=(num_det, num_mech),
        dtype=np.uint8,
    )

    return DEMData(
        name=name,
        num_detectors=num_det,
        num_observables=num_obs,
        num_mechanisms=num_mech,
        probs=probs,
        llrs=llrs,
        mech_dets=mech_dets,
        mech_obs=mech_obs,
        obs_matrix=obs_matrix,
        det_mechs=det_mechs,
        H_csc=H_csc,
        circuit=circuit,
        dem=dem,
        silent_probs={obs: p for (ds, obs), p in merged.items() if not ds},
    )
