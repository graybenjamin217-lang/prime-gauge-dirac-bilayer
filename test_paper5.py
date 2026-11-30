#!/usr/bin/env python3
"""
test_paper5.py
==============
Fast (~3s) standalone unit-test suite verifying the core algebraic theorems of Paper 5:
  1. Active-fiber anchor (||T_k||_2 vs. Paper 4 Table 1, C_p^3 == C_p).
  2. Pure non-Abelian Yang-Mills curvature (Tr(F_12) == 0, S_YM[A] > 0 for k >= 2).
  3. Super-Gaussian Omega_G resolvent lift identity to float64 precision.
  4. Class AIII symmetry table: T-invariance on D_free, T-odd A_mu, exact
     {Sigma_ch, H} == 0, and Z_2 parity P splitting (eta=0) vs. hybridization (eta=3).
  5. Model 5A exact aligned gap capping: min|E| == sqrt(d_min^2 + gamma^2).
"""

import unittest
import numpy as np
from scipy.linalg import eigvalsh

PRIMES = [2, 3, 5, 7, 11]
SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)


def f_feedback(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    m = x > 1e-3
    xm = x[m]
    out[m] = np.exp(((1.0 - xm) / xm) * np.log(xm))
    return out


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


def build_single_layer_2d(k, M, eps0=2.0, shift=(0.0, 0.0), asymmetric_y2=True, n_fft=128):
    ps, L_k, ch = build_active_prime_channels(k)
    d = 2**k - 1
    N1 = 2 * M + 1
    modes = np.arange(-M, M + 1)
    k_vals = (2.0 * np.pi / L_k) * modes
    diff_idx = modes[:, None] - modes[None, :]
    I_N1 = np.eye(N1, dtype=np.complex128)
    I_d = np.eye(d, dtype=np.complex128)

    D = (
        np.kron(np.kron(np.diag(k_vals), I_N1), np.kron(SIGMA_X, I_d))
        + np.kron(np.kron(I_N1, np.diag(k_vals)), np.kron(SIGMA_Y, I_d))
    )
    if abs(eps0) < 1e-15:
        return 0.5 * (D + D.conj().T)

    y = np.linspace(0.0, L_k, n_fft, endpoint=False)
    dy1, dy2 = shift
    c_p = {p: fourier_coeffs_1d(periodic_prime_bump(y, p, L_k), 2 * M) for p in ps}
    phase1 = np.exp(-1.0j * (2.0 * np.pi / L_k) * diff_idx * dy1)

    for p in ps:
        cp = c_p[p]
        base = np.array([[cp[m - n] for n in modes] for m in modes], dtype=np.complex128)
        y2_shift = dy2 - (L_k / float(p) if asymmetric_y2 else 0.0)
        phase2 = np.exp(-1.0j * (2.0 * np.pi / L_k) * diff_idx * y2_shift)
        Cp_c = ch[p].astype(np.complex128)
        D += eps0 * np.kron(np.kron(base * phase1, I_N1), np.kron(SIGMA_X, Cp_c))
        D += eps0 * np.kron(np.kron(I_N1, base * phase2), np.kron(SIGMA_Y, Cp_c))
    return 0.5 * (D + D.conj().T)


def build_moire_blocks(k, M, gamma=2.0, eta=0.0, n_fft=128):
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


class TestPaper5Invariants(unittest.TestCase):

    def test_01_active_fiber_anchor(self):
        ref_norms = {2: 1.770261, 3: 2.505158, 4: 3.205514}
        for k, ref in ref_norms.items():
            _, _, ch = build_active_prime_channels(k)
            norm_val = float(np.linalg.norm(sum(ch.values()), 2))
            self.assertAlmostEqual(norm_val, ref, places=5)
            for C in ch.values():
                self.assertLess(float(np.max(np.abs(C @ C @ C - C))), 1e-14)

    def test_02_pure_nonabelian_yang_mills(self):
        eps0, n_grid = 1.5, 32
        for k in (2, 3):
            ps, L_k, ch = build_active_prime_channels(k)
            y = np.linspace(0.0, L_k, n_grid, endpoint=False)
            dy = L_k / n_grid
            d = 2**k - 1
            A_grid = np.zeros((n_grid, d, d), dtype=np.float64)
            for p in ps:
                A_grid += eps0 * periodic_prime_bump(y, p, L_k)[:, None, None] * ch[p][None, :, :]
            s_ym = 0.0
            max_tr = 0.0
            for i1 in range(n_grid):
                A1 = A_grid[i1]
                F12 = 1.0j * (A1[None, :, :] @ A_grid - A_grid @ A1[None, :, :])
                s_ym += 0.5 * float(np.sum(np.abs(F12)**2)) * (dy * dy)
                max_tr = max(max_tr, float(np.max(np.abs(np.trace(F12, axis1=1, axis2=2)))))
            self.assertGreater(s_ym, 0.5)
            self.assertLess(max_tr, 1e-13)

    def test_03_super_gaussian_resolvent_lift(self):
        u = np.linspace(0.0, 20.0, 500)
        r_tau = 1.0 / (1.0 + u)
        err = float(np.max(np.abs(f_feedback(r_tau) - np.exp(-u * np.log1p(u)))))
        self.assertLess(err, 1e-14)

    def test_04_class_aiii_symmetry_table(self):
        k, M = 2, 2
        d = 2**k - 1
        N2 = (2 * M + 1)**2
        J_mom = np.fliplr(np.eye(N2, dtype=np.complex128))
        U_T = np.kron(J_mom, np.kron(1.0j * SIGMA_Y, np.eye(d, dtype=np.complex128)))

        D_free = build_single_layer_2d(k, M, eps0=0.0, asymmetric_y2=True)
        D_gauge = build_single_layer_2d(k, M, eps0=2.0, asymmetric_y2=True)
        A_only = D_gauge - D_free

        # T-invariant free Dirac, T-odd gauge potential A_mu -> Class AIII
        self.assertLess(float(np.max(np.abs(U_T @ D_free.conj() @ U_T.conj().T - D_free))), 1e-14)
        self.assertLess(float(np.max(np.abs(U_T @ A_only.conj() @ U_T.conj().T + A_only))), 1e-14)
        self.assertGreater(float(np.max(np.abs(U_T @ D_gauge.conj() @ U_T.conj().T - D_gauge))), 0.5)

        # Sigma_ch = tau_z x I x sigma_z x I and P = tau_x x I x sigma_z x I
        S_layer = np.kron(np.eye(N2, dtype=np.complex128), np.kron(SIGMA_Z, np.eye(d, dtype=np.complex128)))
        Z = np.zeros_like(S_layer)
        Sigma_ch = np.block([[S_layer, Z], [Z, -S_layer]])
        P_op = np.block([[Z, S_layer], [S_layer, Z]])

        G_real, _ = build_moire_blocks(k, M, gamma=2.0, eta=0.0)
        H0 = np.block([[D_gauge, G_real], [G_real, -D_gauge]])
        self.assertLess(float(np.max(np.abs(Sigma_ch @ H0 + H0 @ Sigma_ch))), 1e-14)
        self.assertLess(float(np.max(np.abs(P_op @ H0 - H0 @ P_op))), 1e-14)

        G_real, G_brk = build_moire_blocks(k, M, gamma=2.0, eta=3.0)
        off = G_real - 1.0j * G_brk
        H3 = np.block([[D_gauge, off], [off.conj().T, -D_gauge]])
        self.assertLess(float(np.max(np.abs(Sigma_ch @ H3 + H3 @ Sigma_ch))), 1e-14)
        self.assertGreater(float(np.max(np.abs(P_op @ H3 - H3 @ P_op))), 0.1)

    def test_05_model5A_aligned_gap_capping(self):
        k, M, gamma = 2, 2, 1.2
        D0 = build_single_layer_2d(k, M, eps0=2.5, shift=(0.0, 0.0), asymmetric_y2=False)
        d_min = float(np.min(np.abs(eigvalsh(D0))))
        G = gamma * np.eye(D0.shape[0], dtype=np.complex128)
        H = np.block([[D0, G], [G, -D0]])
        H = 0.5 * (H + H.conj().T)
        ev = eigvalsh(H)
        self.assertAlmostEqual(float(np.min(np.abs(ev))), np.sqrt(d_min**2 + gamma**2), places=11)
        self.assertLess(float(np.max(np.abs(ev + ev[::-1]))), 1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
