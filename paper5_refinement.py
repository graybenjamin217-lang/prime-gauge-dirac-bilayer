#!/usr/bin/env python3
"""
paper5_refinement.py
====================
Fast (~40s) refinement & control verification for Paper 5:
  1. Universal Spin-Layer Chiral Symmetry Theorem:
       {Sigma_ch, H_k^{bi}} == 0  where Sigma_ch = tau_z x I_space x sigma_z x I_d
     plus the sigma_z Dirac-mass control experiment showing exact symmetry breaking.
  2. Asymmetric-Axis Gauge Field (breaking the accidental y_1 <-> y_2 mirror):
       A_1(y_1) = eps0 sum_p f~_p(y_1) C_p
       A_2(y_2) = eps0 sum_p f~_p(y_2 + L_k / p) C_p
     tested on Model 5A (5 targeted shifts) and Model 5B (eta = 0, 1.5, 3.0) at k = 3.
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


def chiral_asymmetry(evals):
    e = np.sort(np.real(evals))
    return float(np.max(np.abs(e + e[::-1])))


def build_sigma_ch(N2, d):
    """Universal 2D spin-layer chiral operator: Sigma_ch = tau_z x I_N2 x sigma_z x I_d."""
    layer_ch = np.kron(np.eye(N2, dtype=np.complex128), np.kron(SIGMA_Z, np.eye(d, dtype=np.complex128)))
    return np.block([
        [layer_ch, np.zeros_like(layer_ch)],
        [np.zeros_like(layer_ch), -layer_ch]
    ])


def build_single_layer_2d(k, M, eps0=2.0, shift=(0.0, 0.0), asymmetric_y2=True, n_fft=256):
    """
    Build single-layer 2D Dirac operator on T^2_{L_k}.
    If asymmetric_y2=True, uses h_p(y_2) = f~_p(y_2 + L_k / p) to break y_1 <-> y_2 mirror symmetry.
    """
    ps, L_k, ch = build_active_prime_channels(k)
    d = 2**k - 1
    N1 = 2 * M + 1
    modes = np.arange(-M, M + 1)
    k_vals = (2.0 * np.pi / L_k) * modes
    diff_idx = modes[:, None] - modes[None, :]

    y = np.linspace(0.0, L_k, n_fft, endpoint=False)
    dy1, dy2 = shift
    c_p = {p: fourier_coeffs_1d(periodic_prime_bump(y, p, L_k), 2 * M) for p in ps}

    I_N1 = np.eye(N1, dtype=np.complex128)
    I_d = np.eye(d, dtype=np.complex128)

    K1 = np.kron(np.diag(k_vals), I_N1)
    K2 = np.kron(I_N1, np.diag(k_vals))
    D = np.kron(K1, np.kron(SIGMA_X, I_d)) + np.kron(K2, np.kron(SIGMA_Y, I_d))

    phase1 = np.exp(-1.0j * (2.0 * np.pi / L_k) * diff_idx * dy1)
    for p in ps:
        cp = c_p[p]
        base_mat = np.array([[cp[m - n] for n in modes] for m in modes], dtype=np.complex128)
        G_mat = base_mat * phase1

        # For y_2: f~_p((y_2 - dy2) + L_k/p) -> net shift is dy2 - L_k/p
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


def build_sigma_z_mass_term(k, M, m_z, n_fft=256):
    """
    Control perturbation breaking Sigma_ch = tau_z x I x sigma_z x I:
      M_z = m_z * (tau_0 x sum_p f~_p(y_1) x sigma_z x C_p).
    """
    ps, L_k, ch = build_active_prime_channels(k)
    d = 2**k - 1
    N1 = 2 * M + 1
    modes = np.arange(-M, M + 1)
    y = np.linspace(0.0, L_k, n_fft, endpoint=False)
    I_N1 = np.eye(N1, dtype=np.complex128)

    M_layer = np.zeros((N1 * N1 * 2 * d, N1 * N1 * 2 * d), dtype=np.complex128)
    for p in ps:
        cp = fourier_coeffs_1d(periodic_prime_bump(y, p, L_k), 2 * M)
        G_mat = np.array([[cp[m - n] for n in modes] for m in modes], dtype=np.complex128)
        M_layer += m_z * np.kron(np.kron(G_mat, I_N1), np.kron(SIGMA_Z, ch[p].astype(np.complex128)))
    M_layer = 0.5 * (M_layer + M_layer.conj().T)
    Z = np.zeros_like(M_layer)
    return np.block([[M_layer, Z], [Z, M_layer]])


def run_test1_chiral_theorem_and_control(k=2, M=5):
    print("=" * 76)
    print(f"TEST 1: Universal Chiral Symmetry Sigma_ch & sigma_z Mass Control (k={k}, M={M})")
    print("=" * 76)
    d = 2**k - 1
    N2 = (2 * M + 1)**2
    Sigma_ch = build_sigma_ch(N2, d)

    D0 = build_single_layer_2d(k, M, eps0=2.0, shift=(0.0, 0.0), asymmetric_y2=True)
    G_real, G_brk = build_moire_blocks(k, M, gamma=2.0, eta=3.0)
    off = G_real - 1.0j * G_brk
    H_base = np.block([[D0, off], [off.conj().T, -D0]])
    H_base = 0.5 * (H_base + H_base.conj().T)

    for m_z in [0.0, 0.25, 0.75]:
        H = H_base if m_z == 0.0 else H_base + build_sigma_z_mass_term(k, M, m_z)
        anticomm = float(np.max(np.abs(Sigma_ch @ H + H @ Sigma_ch)))
        evals = eigvalsh(H)
        asym = chiral_asymmetry(evals)
        gap = float(np.min(np.abs(evals)))
        print(f"  m_z = {m_z:4.2f}: ||{{Sigma_ch, H}}||_max = {anticomm:.3e}, "
              f"chiral asym = {asym:.6f}, min|E| = {gap:.6f}")


def run_test2_asymmetric_5A(k=3, M=4, eps0=2.5, gamma=1.2):
    print("\n" + "=" * 76)
    print(f"TEST 2: Model 5A with Asymmetric Axes h_p(y_2)=f~_p(y_2+L_k/p) (k={k}, M={M})")
    print("=" * 76)
    ps, L_k, _ = build_active_prime_channels(k)
    d = 2**k - 1
    N2 = (2 * M + 1)**2
    Sigma_ch = build_sigma_ch(N2, d)

    D_plus = build_single_layer_2d(k, M, eps0=eps0, shift=(0.0, 0.0), asymmetric_y2=True)
    N = D_plus.shape[0]
    G = gamma * np.eye(N, dtype=np.complex128)

    shifts = [
        ("(0, 0) [aligned]", (0.0, 0.0)),
        ("(L_k/2, 0)", (0.5 * L_k, 0.0)),
        ("(0, L_k/2)", (0.0, 0.5 * L_k)),
        ("(L_k/2, L_k/2)", (0.5 * L_k, 0.5 * L_k)),
        ("(0.37 L_k, 0.23 L_k)", (0.37 * L_k, 0.23 * L_k)),
    ]
    gap0 = None
    for label, sh in shifts:
        D_minus = D_plus if sh == (0.0, 0.0) else build_single_layer_2d(
            k, M, eps0=eps0, shift=sh, asymmetric_y2=True
        )
        H = np.block([[D_plus, G], [G, -D_minus]])
        H = 0.5 * (H + H.conj().T)
        anticomm = float(np.max(np.abs(Sigma_ch @ H + H @ Sigma_ch)))
        evals = eigvalsh(H)
        gap = float(np.min(np.abs(evals)))
        if gap0 is None:
            gap0 = gap
        r_pos = mean_spacing_ratio(evals[evals > 0])
        asym = chiral_asymmetry(evals)
        print(f"  {label:20s}: min|E|={gap:.6f} ({gap0/gap:4.1f}x), "
              f"<r>_+={r_pos:.4f}, asym={asym:.2e}, ||{{Sig,H}}||={anticomm:.1e}")


def run_test3_asymmetric_5B(k=3, M=4, eps0=2.0, gamma=2.0):
    print("\n" + "=" * 76)
    print(f"TEST 3: Model 5B with Asymmetric Axes (k={k}, M={M}, eps0={eps0}, gamma={gamma})")
    print("=" * 76)
    D0 = build_single_layer_2d(k, M, eps0=eps0, shift=(0.0, 0.0), asymmetric_y2=True)
    for eta in [0.0, 1.5, 3.0]:
        G_real, G_brk = build_moire_blocks(k, M, gamma=gamma, eta=eta)
        off = G_real if G_brk is None else (G_real - 1.0j * G_brk)
        H = np.block([[D0, off], [off.conj().T, -D0]])
        H = 0.5 * (H + H.conj().T)
        evals = eigvalsh(H)
        gap = float(np.min(np.abs(evals)))
        asym = chiral_asymmetry(evals)
        r_pos = mean_spacing_ratio(evals[evals > 0])
        print(f"  eta = {eta:3.1f}: min|E| = {gap:.6f}, chiral asym = {asym:.2e}, <r>_+ = {r_pos:.4f}")


if __name__ == "__main__":
    t0 = time.time()
    run_test1_chiral_theorem_and_control(k=2, M=5)
    run_test2_asymmetric_5A(k=3, M=4, eps0=2.5, gamma=1.2)
    run_test3_asymmetric_5B(k=3, M=4, eps0=2.0, gamma=2.0)
    print(f"\nTotal runtime: {time.time() - t0:.2f} s")
