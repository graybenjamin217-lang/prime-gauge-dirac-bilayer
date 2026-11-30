#!/usr/bin/env python3
"""
paper5_convergence.py
=====================
Targeted k = 3 Fourier-cutoff convergence (M = 4, 5, 6) and exact symmetry
verification for Paper 5:

  CHECK A (Algebraic Symmetry Table at k = 3, M = 4):
    - Time-reversal T = (I_tau x J_mom x i*sigma_y x I_d) K:
        * Preserved by free 2D Dirac kinetic operator D_free (err = 0.0)
        * Broken by non-Abelian prime gauge potential A_mu (explaining Class AIII
          Chiral GUE rather than Class BDI Chiral GOE)
    - Universal spin-layer chiral symmetry Sigma_ch = tau_z x I x sigma_z x I:
        * {Sigma_ch, H} == 0 at both eta = 0 and eta = 3.0
    - Commuting Z_2 parity P = tau_x x I x sigma_z x I:
        * [P, H] == 0 at eta = 0 (two-sector split), [P, H] != 0 at eta = 3.0

  CHECK B (Model 5A Convergence at k = 3, M = 4 -> 5 -> 6):
    - Symmetric axes: aligned (0,0) vs. half-period pinch (L_3/2, L_3/2)
    - Asymmetric axes h_p(y_2) = f~_p(y_2 + L_3/p): generic shift (0.37 L_3, 0.23 L_3)

  CHECK C (Model 5B Convergence at k = 3, M = 4 -> 5 -> 6):
    - Asymmetric axes, eps0 = 2.0, gamma = 2.0:
      eta = 0.0 (parity-split) vs. eta = 3.0 (Class AIII Chiral GUE lock-in)
"""

import time
import numpy as np
from scipy.linalg import eigvalsh

PRIMES = [2, 3, 5, 7, 11]
SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)


def periodic_prime_bump(y, p, L_k, n_neg=2, n_pos=45):
    y = np.asarray(y, dtype=np.float64)
    ln_p = np.log(float(p))
    total = np.zeros_like(y)
    for n in range(-n_neg, n_pos + 1):
        u = y + n * L_k - ln_p
        val = np.zeros_like(u)
        m = u > -6.0
        um = u[m]
        val[m] = np.exp(-um * (1.0 - np.exp(-um)))
        total += val
        if n > 2 and np.max(val) < 1e-17:
            break
    return total


def build_active_prime_channels(k):
    ps = PRIMES[:k]
    P_hat = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    R_hats = {
        q: np.array([[1.0, -np.sqrt(q - 1.0)], [-np.sqrt(q - 1.0), -1.0]]) / np.sqrt(q)
        for q in ps
    }
    channels = {}
    for p in ps:
        mat = np.array([[1.0]], dtype=np.float64)
        for q in ps:
            mat = np.kron(mat, P_hat if q == p else R_hats[q])
        channels[p] = mat[:-1, :-1].copy()
    return ps, float(np.sum(np.log(ps))), channels


def fourier_coeffs_1d(func_vals, M_max):
    N = len(func_vals)
    fft_vals = np.fft.fft(func_vals) / N
    return {r: fft_vals[r % N] for r in range(-M_max, M_max + 1)}


def mean_spacing_ratio(evals, bulk_frac=0.6):
    e = np.sort(np.real(evals))
    lo = int(0.5 * (1.0 - bulk_frac) * len(e))
    eb = e[lo:len(e) - lo]
    diffs = np.diff(eb)
    diffs = diffs[diffs > 1e-12]
    if len(diffs) < 3:
        return np.nan
    return float(np.mean(np.minimum(diffs[:-1], diffs[1:]) / np.maximum(diffs[:-1], diffs[1:])))


def mean_spacing_ratio_window(evals, e_lo, e_hi):
    """Fixed-energy-window <r> for cutoff-independent bulk convergence."""
    e = np.sort(np.real(evals))
    eb = e[(e >= e_lo) & (e <= e_hi)]
    diffs = np.diff(eb)
    diffs = diffs[diffs > 1e-12]
    if len(diffs) < 3:
        return np.nan, len(eb)
    r = float(np.mean(np.minimum(diffs[:-1], diffs[1:]) / np.maximum(diffs[:-1], diffs[1:])))
    return r, len(eb)


def chiral_asymmetry(evals):
    e = np.sort(np.real(evals))
    return float(np.max(np.abs(e + e[::-1])))


def build_single_layer_2d(k, M, eps0=2.0, shift=(0.0, 0.0), asymmetric_y2=True, n_fft=256):
    ps, L_k, ch = build_active_prime_channels(k)
    d = 2**k - 1
    N1 = 2 * M + 1
    modes = np.arange(-M, M + 1)
    k_vals = (2.0 * np.pi / L_k) * modes
    diff_idx = modes[:, None] - modes[None, :]

    I_N1 = np.eye(N1, dtype=np.complex128)
    I_d = np.eye(d, dtype=np.complex128)

    K1 = np.kron(np.diag(k_vals), I_N1)
    K2 = np.kron(I_N1, np.diag(k_vals))
    D = np.kron(K1, np.kron(SIGMA_X, I_d)) + np.kron(K2, np.kron(SIGMA_Y, I_d))

    if abs(eps0) < 1e-15:
        return 0.5 * (D + D.conj().T)

    y = np.linspace(0.0, L_k, n_fft, endpoint=False)
    dy1, dy2 = shift
    c_p = {p: fourier_coeffs_1d(periodic_prime_bump(y, p, L_k), 2 * M) for p in ps}
    phase1 = np.exp(-1.0j * (2.0 * np.pi / L_k) * diff_idx * dy1)

    for p in ps:
        cp = c_p[p]
        base_mat = np.array([[cp[m - n] for n in modes] for m in modes], dtype=np.complex128)
        G_mat = base_mat * phase1

        y2_shift = dy2 - (L_k / float(p) if asymmetric_y2 else 0.0)
        phase2 = np.exp(-1.0j * (2.0 * np.pi / L_k) * diff_idx * y2_shift)
        H_mat = base_mat * phase2

        Cp_c = ch[p].astype(np.complex128)
        D += eps0 * np.kron(np.kron(G_mat, I_N1), np.kron(SIGMA_X, Cp_c))
        D += eps0 * np.kron(np.kron(I_N1, H_mat), np.kron(SIGMA_Y, Cp_c))

    return 0.5 * (D + D.conj().T)


def build_moire_blocks(k, M, gamma=2.0, eta=0.0, n_fft=256):
    ps, L_k, ch = build_active_prime_channels(k)
    d = 2**k - 1
    N1 = 2 * M + 1
    N2 = N1 * N1
    modes = np.arange(-M, M + 1)

    y = np.linspace(0.0, L_k, n_fft, endpoint=False)
    c_p = {p: fourier_coeffs_1d(periodic_prime_bump(y, p, L_k), 2 * M) for p in ps}

    G_real = np.zeros((N2 * 2 * d, N2 * 2 * d), dtype=np.complex128)
    for p in ps:
        cp = c_p[p]
        W_p = np.zeros((N2, N2), dtype=np.complex128)
        for i1, m1 in enumerate(modes):
            for i2, m2 in enumerate(modes):
                row = i1 * N1 + i2
                for j1, n1 in enumerate(modes):
                    r = m1 - n1
                    n2 = m2 + r
                    if -M <= n2 <= M:
                        W_p[row, j1 * N1 + (n2 + M)] = cp[r]
        G_real += gamma * np.kron(W_p, np.kron(I2, ch[p].astype(np.complex128)))

    G_real = 0.5 * (G_real + G_real.conj().T)
    if abs(eta) < 1e-15:
        return G_real, None

    G_1d = {
        p: np.array([[c_p[p][m - n] for n in modes] for m in modes], dtype=np.complex128)
        for p in ps
    }
    G_brk = np.zeros_like(G_real)
    for idx_a, p in enumerate(ps):
        for q in ps[idx_a + 1:]:
            comm_pq = 1.0j * (ch[p] @ ch[q] - ch[q] @ ch[p])
            G_brk += eta * np.kron(np.kron(G_1d[p], G_1d[q]), np.kron(I2, comm_pq))
    G_brk = 0.5 * (G_brk + G_brk.conj().T)
    return G_real, G_brk


# ==============================================================================
# CHECK A: Exact Class AIII Symmetry Table (T, Sigma_ch, P)
# ==============================================================================

def run_checkA_symmetry_table(k=3, M=4):
    print("=" * 78)
    print(f"CHECK A: Exact Class AIII Symmetry Verification (k={k}, M={M})")
    print("=" * 78)
    d = 2**k - 1
    N1 = 2 * M + 1
    N2 = N1 * N1

    # Momentum reversal J_mom (m1, m2) -> (-m1, -m2) is the anti-diagonal identity on C^{N2}
    J_mom = np.fliplr(np.eye(N2, dtype=np.complex128))
    U_T_layer = np.kron(J_mom, np.kron(1.0j * SIGMA_Y, np.eye(d, dtype=np.complex128)))

    # 1. Free 2D Dirac kinetic operator vs. gauged operator under T = U_T K
    D_free = build_single_layer_2d(k, M, eps0=0.0, asymmetric_y2=True)
    D_gauge = build_single_layer_2d(k, M, eps0=2.0, asymmetric_y2=True)
    A_only = D_gauge - D_free

    T_Dfree_Tinv = U_T_layer @ D_free.conj() @ U_T_layer.conj().T
    T_A_Tinv = U_T_layer @ A_only.conj() @ U_T_layer.conj().T
    T_Dgauge_Tinv = U_T_layer @ D_gauge.conj() @ U_T_layer.conj().T

    print(f"  ||T D_free T^-1  - D_free||_max  = {np.max(np.abs(T_Dfree_Tinv - D_free)):.3e}  (T-invariant)")
    print(f"  ||T A_mu   T^-1  + A_mu  ||_max  = {np.max(np.abs(T_A_Tinv + A_only)):.3e}  (A_mu is T-odd)")
    print(f"  ||T D_k^2D T^-1  - D_k^2D||_max  = {np.max(np.abs(T_Dgauge_Tinv - D_gauge)):.3e}  (T broken by A_mu)")

    # 2. Bilayer Sigma_ch = tau_z x I x sigma_z x I and P = tau_x x I x sigma_z x I
    S_layer = np.kron(np.eye(N2, dtype=np.complex128), np.kron(SIGMA_Z, np.eye(d, dtype=np.complex128)))
    Z = np.zeros_like(S_layer)
    Sigma_ch = np.block([[S_layer, Z], [Z, -S_layer]])
    P_op = np.block([[Z, S_layer], [S_layer, Z]])

    for eta in (0.0, 3.0):
        G_real, G_brk = build_moire_blocks(k, M, gamma=2.0, eta=eta)
        off = G_real if G_brk is None else (G_real - 1.0j * G_brk)
        H = np.block([[D_gauge, off], [off.conj().T, -D_gauge]])
        H = 0.5 * (H + H.conj().T)
        ac_sig = float(np.max(np.abs(Sigma_ch @ H + H @ Sigma_ch)))
        cm_P = float(np.max(np.abs(P_op @ H - H @ P_op)))
        print(f"  Model 5B (eta={eta:3.1f}): ||{{Sigma_ch, H}}||_max = {ac_sig:.3e}, "
              f"||[P, H]||_max = {cm_P:.3e}")


# ==============================================================================
# CHECK B: Model 5A Convergence at k = 3 across M = 4, 5, 6
# ==============================================================================

def run_checkB_model5A_convergence(M_list=(4, 5, 6), eps0=2.5, gamma=1.2):
    print("\n" + "=" * 78)
    print(f"CHECK B: Model 5A Fourier-Cutoff Convergence at k=3 (M={M_list}, eps0={eps0}, gamma={gamma})")
    print("=" * 78)
    _, L3, _ = build_active_prime_channels(3)

    print("  (1) Symmetric axes: aligned (0,0) vs. half-period pinch (L_3/2, L_3/2):")
    for M in M_list:
        t1 = time.time()
        D0 = build_single_layer_2d(3, M, eps0=eps0, shift=(0.0, 0.0), asymmetric_y2=False)
        d_min = float(np.min(np.abs(eigvalsh(D0))))
        gap_aligned = float(np.sqrt(d_min**2 + gamma**2))

        D_half = build_single_layer_2d(3, M, eps0=eps0, shift=(0.5 * L3, 0.5 * L3), asymmetric_y2=False)
        G = gamma * np.eye(D0.shape[0], dtype=np.complex128)
        H_half = np.block([[D0, G], [G, -D_half]])
        H_half = 0.5 * (H_half + H_half.conj().T)
        ev = eigvalsh(H_half)
        gap_pinch = float(np.min(np.abs(ev)))
        contrast = gap_aligned / gap_pinch
        r_bulk = mean_spacing_ratio(ev[ev > 0])
        print(f"    M={M} (N={H_half.shape[0]:4d}): aligned={gap_aligned:.6f}, pinch={gap_pinch:.6f}, "
              f"contrast={contrast:5.2f}x, <r>_+={r_bulk:.4f}  [{time.time()-t1:.1f}s]")

    print("  (2) Asymmetric axes h_p(y_2)=f~_p(y_2+L_3/p): generic shift (0.37 L_3, 0.23 L_3):")
    for M in M_list:
        t1 = time.time()
        D0 = build_single_layer_2d(3, M, eps0=eps0, shift=(0.0, 0.0), asymmetric_y2=True)
        d_min = float(np.min(np.abs(eigvalsh(D0))))
        gap_aligned = float(np.sqrt(d_min**2 + gamma**2))

        D_gen = build_single_layer_2d(3, M, eps0=eps0, shift=(0.37 * L3, 0.23 * L3), asymmetric_y2=True)
        G = gamma * np.eye(D0.shape[0], dtype=np.complex128)
        H_gen = np.block([[D0, G], [G, -D_gen]])
        H_gen = 0.5 * (H_gen + H_gen.conj().T)
        ev = eigvalsh(H_gen)
        gap_gen = float(np.min(np.abs(ev)))
        r_bulk = mean_spacing_ratio(ev[ev > 0])
        r_win, n_win = mean_spacing_ratio_window(ev, 2.0, 7.5)
        asym = chiral_asymmetry(ev)
        print(f"    M={M} (N={H_gen.shape[0]:4d}): aligned={gap_aligned:.6f}, gen={gap_gen:.6f} "
              f"({gap_aligned/gap_gen:.2f}x), <r>_+={r_bulk:.4f}, <r>_[2,7.5]={r_win:.4f} (n={n_win}), "
              f"asym={asym:.1e}  [{time.time()-t1:.1f}s]")


# ==============================================================================
# CHECK C: Model 5B Convergence at k = 3 across M = 4, 5, 6
# ==============================================================================

def run_checkC_model5B_convergence(M_list=(4, 5, 6), eps0=2.0, gamma=2.0):
    print("\n" + "=" * 78)
    print(f"CHECK C: Model 5B Fourier-Cutoff Convergence at k=3 (M={M_list}, eps0={eps0}, gamma={gamma})")
    print("=" * 78)
    for eta in (0.0, 3.0):
        label = "parity-split (P intact)" if eta == 0.0 else "Class AIII Chiral GUE (P broken)"
        print(f"  eta = {eta:3.1f} [{label}]:")
        for M in M_list:
            t1 = time.time()
            D0 = build_single_layer_2d(3, M, eps0=eps0, shift=(0.0, 0.0), asymmetric_y2=True)
            G_real, G_brk = build_moire_blocks(3, M, gamma=gamma, eta=eta)
            off = G_real if G_brk is None else (G_real - 1.0j * G_brk)
            H = np.block([[D0, off], [off.conj().T, -D0]])
            H = 0.5 * (H + H.conj().T)
            ev = eigvalsh(H)
            gap = float(np.min(np.abs(ev)))
            asym = chiral_asymmetry(ev)
            r_bulk = mean_spacing_ratio(ev[ev > 0])
            r_win, n_win = mean_spacing_ratio_window(ev, 2.0, 7.5)
            print(f"    M={M} (N={H.shape[0]:4d}): min|E|={gap:.6f}, <r>_+={r_bulk:.4f}, "
                  f"<r>_[2,7.5]={r_win:.4f} (n={n_win}), asym={asym:.1e}  [{time.time()-t1:.1f}s]")


if __name__ == "__main__":
    t0 = time.time()
    run_checkA_symmetry_table(k=3, M=4)
    run_checkB_model5A_convergence(M_list=(4, 5, 6), eps0=2.5, gamma=1.2)
    run_checkC_model5B_convergence(M_list=(4, 5, 6), eps0=2.0, gamma=2.0)
    print(f"\nTotal runtime: {time.time() - t0:.2f} s")
