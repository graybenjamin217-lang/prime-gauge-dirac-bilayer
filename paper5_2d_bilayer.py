#!/usr/bin/env python3
"""
paper5_2d_bilayer.py
====================
Standalone numerical verification suite for Paper 5:
  2D Dirac Bilayer Operators with Non-Abelian Prime-Channel Gauge Fields on T^2_{L_k}

Implements and tests:
  0. Paper 4 anchor check on the irreducible active fiber V_{chi_0}^{act} (dim 2^k - 1).
  1. Pure non-Abelian Yang-Mills curvature F_12 = i[A_1(y_1), A_2(y_2)] and action S_YM[A].
  2. 2D Weyl counting law N(|H| <= E) ~ (L_k^2 / pi)(2^k - 1) E^2 and Omega_G resolvent lift.
  3. Model 5A: Shifted constant-tunneling 2D bilayer H_k^{shift}(Delta y_1, Delta y_2, gamma)
       - Exact gap capping at (0, 0)
       - Exact glide-chiral +/-E symmetry at all three half-period points
       - 2D shift-plane gap pinch & level-spacing <r> scan
  4. Model 5B: Prime-moire spatially modulated 2D bilayer H_k^{moire}(gamma, eta)
       - Exact chiral +/-E symmetry for real diagonal prime-shear stripes w_p(y_1 - y_2)
       - Gap vs. commutator-drag sweep and chiral-breaking (eta > 0) GUE shift
"""

import time
import numpy as np
from scipy.linalg import eigvalsh

# ==============================================================================
# 1. Core Primitives: Feedback Generator, Periodic Bumps, Active Fiber C_p
# ==============================================================================

PRIMES = [2, 3, 5, 7, 11, 13, 17, 19]

SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)


def f_feedback(x):
    """Scalar feedback generator f(x) = x^(1/x - 1) on [0, inf), float64-exact."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    mask = x > 1e-3  # f(1e-3) ~ exp(-6901) == 0.0 in IEEE 754 float64
    xm = x[mask]
    out[mask] = np.exp(((1.0 - xm) / xm) * np.log(xm))
    return out


def periodic_prime_bump(y, p, L_k, n_neg=2, n_pos=45):
    """
    Smooth L_k-periodicized prime bump:
      f~_p(y) = sum_{n in Z} f(exp(y + n*L_k - ln p)).
    """
    y = np.asarray(y, dtype=np.float64)
    ln_p = np.log(float(p))
    total = np.zeros_like(y)
    # Super-exponential decay for negative args, exp(-y) decay for positive args
    for n in range(-n_neg, n_pos + 1):
        u = y + n * L_k - ln_p
        # V(u) = u*(1 - exp(-u)); clamp extreme negative u to avoid overflow in exp(-u)
        val = np.zeros_like(u)
        m = u > -6.0
        um = u[m]
        V = um * (1.0 - np.exp(-um))
        val[m] = np.exp(-V)
        total += val
        if n > 2 and np.max(val) < 1e-17:
            break
    return total


def build_active_prime_channels(k):
    """
    Construct the k normalized prime channels C_p restricted to the irreducible
    active fiber V_{chi_0}^{act} of dimension d_k = 2^k - 1 in the U-rotated basis
    of Paper 4 (Theorem 2.1).
    """
    ps = PRIMES[:k]
    P_hat = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    R_hats = {}
    for q in ps:
        sq = np.sqrt(q - 1.0)
        R_hats[q] = np.array([[1.0, -sq], [-sq, -1.0]], dtype=np.float64) / np.sqrt(q)

    channels = {}
    for p in ps:
        mat = np.array([[1.0]], dtype=np.float64)
        for q in ps:
            mat = np.kron(mat, P_hat if q == p else R_hats[q])
        # Silent common-kernel state |w> is the last basis vector |11...1>
        channels[p] = mat[:-1, :-1].copy()

    L_k = float(np.sum(np.log(ps)))
    return ps, L_k, channels


def fourier_coeffs_1d(func_vals, M_max):
    """
    Given func_vals on a uniform grid y_j = j * L / N_grid (j = 0..N_grid-1),
    return Fourier coefficients c[r] = (1/L) int_0^L g(y) exp(-2pi i r y / L) dy
    for r in [-M_max, ..., M_max], indexed via dict or offset array.
    """
    N = len(func_vals)
    fft_vals = np.fft.fft(func_vals) / N
    coeffs = {}
    for r in range(-M_max, M_max + 1):
        coeffs[r] = fft_vals[r % N]
    return coeffs


def mean_spacing_ratio(evals, bulk_frac=0.6):
    """
    Compute mean consecutive level-spacing ratio <r> on sorted eigenvalues
    (GOE ~ 0.5307, GUE ~ 0.5996, Poisson ~ 0.3863).
    """
    e = np.sort(np.real(evals))
    n = len(e)
    if n < 10:
        return np.nan
    lo = int(0.5 * (1.0 - bulk_frac) * n)
    hi = n - lo
    eb = e[lo:hi]
    diffs = np.diff(eb)
    # Filter exact degeneracies only if numerical noise
    diffs = diffs[diffs > 1e-12]
    if len(diffs) < 3:
        return np.nan
    ratios = np.minimum(diffs[:-1], diffs[1:]) / np.maximum(diffs[:-1], diffs[1:])
    return float(np.mean(ratios))


def chiral_asymmetry(evals):
    """Measure max ||E_j + E_{-j}|| (0.0 for exact +/-E pairing)."""
    e = np.sort(np.real(evals))
    return float(np.max(np.abs(e + e[::-1])))


# ==============================================================================
# 2. Check 0: Anchor Against Paper 4 Table 1
# ==============================================================================

def run_check0_anchor():
    print("=" * 76)
    print("CHECK 0: Active-Fiber Anchor Against Paper 4 Table 1 (k = 2, 3, 4)")
    print("=" * 76)
    ref_norms = {2: 1.770261, 3: 2.505158, 4: 3.205514}
    for k in (2, 3, 4):
        ps, L_k, ch = build_active_prime_channels(k)
        T_k = sum(ch.values())
        norm_val = float(np.linalg.norm(T_k, 2))
        ps_res = max(float(np.max(np.abs(C @ C @ C - C))) for C in ch.values())
        err = abs(norm_val - ref_norms[k])
        print(f"  k={k} (d={2**k-1:2d}, L_k={L_k:.4f}): ||T_k||_2 = {norm_val:.6f} "
              f"(ref {ref_norms[k]:.6f}, diff={err:.2e}), max||C^3-C||_inf = {ps_res:.2e}")


# ==============================================================================
# 3. Check 1: Non-Abelian Yang-Mills Curvature F_12 & Action S_YM[A]
# ==============================================================================

def run_check1_yang_mills(eps0=1.5, n_grid=64):
    print("\n" + "=" * 76)
    print(f"CHECK 1: Pure Non-Abelian Yang-Mills Curvature on T^2_{{L_k}} (eps0={eps0})")
    print("=" * 76)
    print("  Separable gauge field: A_1(y_1) = eps0 sum_p f~_p(y_1) C_p, "
          "A_2(y_2) = eps0 sum_p f~_p(y_2) C_p")
    print("  Abelian curl d_1 A_2 - d_2 A_1 == 0 identically; F_12 = i[A_1, A_2].")

    for k in (2, 3, 4):
        ps, L_k, ch = build_active_prime_channels(k)
        y = np.linspace(0.0, L_k, n_grid, endpoint=False)
        dy = L_k / n_grid

        # Precompute A_1(y_1) and A_2(y_2) along 1D grid (identical function of coord)
        bumps = {p: periodic_prime_bump(y, p, L_k) for p in ps}
        d = 2**k - 1
        A_grid = np.zeros((n_grid, d, d), dtype=np.float64)
        for p in ps:
            A_grid += eps0 * bumps[p][:, None, None] * ch[p][None, :, :]

        # Evaluate F_12(y_1, y_2) = i [A_1(y_1), A_2(y_2)] on the 2D grid
        # Using vectorized matmul: shape (n_grid, n_grid, d, d) -> loop over i1 for low RAM
        s_ym = 0.0
        max_spec = 0.0
        max_trace = 0.0
        for i1 in range(n_grid):
            A1 = A_grid[i1]
            # Commutator [A1, A2] for all i2 at once
            comm = A1[None, :, :] @ A_grid - A_grid @ A1[None, :, :]
            F12 = 1.0j * comm
            frob_sq = np.sum(np.abs(F12)**2, axis=(1, 2))
            s_ym += 0.5 * np.sum(frob_sq) * (dy * dy)
            tr_vals = np.abs(np.trace(F12, axis1=1, axis2=2))
            max_trace = max(max_trace, float(np.max(tr_vals)))
            # Spectral norm sample
            if i1 % 4 == 0:
                for i2 in range(0, n_grid, 4):
                    max_spec = max(max_spec, float(np.linalg.norm(F12[i2], 2)))

        print(f"  k={k} (d={d:2d}, L_k={L_k:.4f}): S_YM[A] = {s_ym:10.4f}, "
              f"max||F_12||_2 ~ {max_spec:.4f}, max|Tr(F_12)| = {max_trace:.2e}")


# ==============================================================================
# 4. 2D Dirac Layer & Bilayer Matrix Builders in the 2D Fourier Basis
# ==============================================================================

def build_single_layer_2d(k, M, eps0=1.5, shift=(0.0, 0.0), n_fft=256):
    """
    Build the single-layer 2D Dirac operator on L^2(T^2_{L_k}) x C^2_spin x V_{chi_0}^{act}:
      D_k^{2D}(y - shift) = sigma_x (-i d_{y_1} + A_1(y_1 - dy1))
                          + sigma_y (-i d_{y_2} + A_2(y_2 - dy2))
    Matrix dimension: (2M+1)^2 * 2 * (2^k - 1).
    """
    ps, L_k, ch = build_active_prime_channels(k)
    d = 2**k - 1
    N1 = 2 * M + 1
    modes = np.arange(-M, M + 1)
    k_vals = (2.0 * np.pi / L_k) * modes

    # 1D Fourier coefficients of periodic bumps f~_p
    y = np.linspace(0.0, L_k, n_fft, endpoint=False)
    dy1, dy2 = shift
    c_p = {p: fourier_coeffs_1d(periodic_prime_bump(y, p, L_k), 2 * M) for p in ps}

    # Build 1D Toeplitz multiplication matrices G_p (for y_1 - dy1) and H_p (for y_2 - dy2)
    # Entry (m, n) = c_p[m - n] * exp(-i * 2pi (m - n) * shift / L_k)
    diff_idx = modes[:, None] - modes[None, :]
    phase1 = np.exp(-1.0j * (2.0 * np.pi / L_k) * diff_idx * dy1)
    phase2 = np.exp(-1.0j * (2.0 * np.pi / L_k) * diff_idx * dy2)

    I_N1 = np.eye(N1, dtype=np.complex128)
    I_d = np.eye(d, dtype=np.complex128)

    # Free momentum terms: (k_1 x I_N1) x sigma_x x I_d + (I_N1 x k_2) x sigma_y x I_d
    K1 = np.kron(np.diag(k_vals), I_N1)
    K2 = np.kron(I_N1, np.diag(k_vals))
    D = np.kron(K1, np.kron(SIGMA_X, I_d)) + np.kron(K2, np.kron(SIGMA_Y, I_d))

    # Gauge potential terms
    for p in ps:
        cp = c_p[p]
        G_mat = np.array([[cp[m - n] for n in modes] for m in modes], dtype=np.complex128) * phase1
        H_mat = np.array([[cp[m - n] for n in modes] for m in modes], dtype=np.complex128) * phase2

        Cp_c = ch[p].astype(np.complex128)
        D += eps0 * np.kron(np.kron(G_mat, I_N1), np.kron(SIGMA_X, Cp_c))
        D += eps0 * np.kron(np.kron(I_N1, H_mat), np.kron(SIGMA_Y, Cp_c))

    # Enforce exact Hermiticity against float roundoff
    return 0.5 * (D + D.conj().T)


def build_bilayer_5A(k, M, eps0=1.5, gamma=1.2, shift=(0.0, 0.0)):
    """
    Model 5A: Shifted constant-tunneling 2D bilayer:
      H_k^{shift} = [[ D_k^{2D}(y),  gamma I ],
                     [ gamma I,     -D_k^{2D}(y - shift) ]]
    """
    D_plus = build_single_layer_2d(k, M, eps0=eps0, shift=(0.0, 0.0))
    if shift == (0.0, 0.0):
        D_minus = D_plus
    else:
        D_minus = build_single_layer_2d(k, M, eps0=eps0, shift=shift)
    N = D_plus.shape[0]
    G = gamma * np.eye(N, dtype=np.complex128)
    H = np.block([[D_plus, G], [G, -D_minus]])
    return 0.5 * (H + H.conj().T), D_plus


def build_moire_tunneling(k, M, gamma=1.0, eta=0.0, n_fft=256):
    """
    Build spatially modulated prime-moire interlayer tunneling block on L^2(T^2) x C^2 x V_act:
      Gamma_k(y_1, y_2) = gamma * sum_p f~_p(y_1 - y_2) (I_spin x C_p)
                        + i * eta * sum_{p < q} f~_p(y_1) f~_q(y_2) (I_spin x [C_p, C_q])
    Note: Real part is Hermitian (preserves tau_y chiral symmetry);
          imaginary commutator part is Hermitian (i * antisymmetric = Hermitian),
          breaks time-reversal invariance, and with tau_y coupling breaks chiral symmetry.
    """
    ps, L_k, ch = build_active_prime_channels(k)
    d = 2**k - 1
    N1 = 2 * M + 1
    N2 = N1 * N1
    modes = np.arange(-M, M + 1)

    y = np.linspace(0.0, L_k, n_fft, endpoint=False)
    c_p = {p: fourier_coeffs_1d(periodic_prime_bump(y, p, L_k), 2 * M) for p in ps}

    # Build diagonal-stripe spatial matrix W_p for f~_p(y_1 - y_2)
    # Nonzero iff (m1 - n1) + (m2 - n2) == 0, with value c_p[m1 - n1]
    Gamma_real = np.zeros((N2 * 2 * d, N2 * 2 * d), dtype=np.complex128)
    for p in ps:
        cp = c_p[p]
        W_p = np.zeros((N2, N2), dtype=np.complex128)
        for i1, m1 in enumerate(modes):
            for i2, m2 in enumerate(modes):
                row = i1 * N1 + i2
                for j1, n1 in enumerate(modes):
                    r = m1 - n1
                    n2 = m2 + r  # so m2 - n2 = -r
                    if -M <= n2 <= M:
                        j2 = n2 + M
                        col = j1 * N1 + j2
                        W_p[row, col] = cp[r]
        Gamma_real += gamma * np.kron(W_p, np.kron(I2, ch[p].astype(np.complex128)))

    if abs(eta) < 1e-15:
        return 0.5 * (Gamma_real + Gamma_real.conj().T), None

    # Chiral-breaking / TRI-breaking off-diagonal term placed on tau_y
    # i * [C_p, C_q] is Hermitian, so placing it on tau_y gives a Hermitian bilayer
    # that breaks BOTH time-reversal and tau_y chiral symmetry.
    Gamma_brk = np.zeros((N2 * 2 * d, N2 * 2 * d), dtype=np.complex128)
    G_1d = {}
    for p in ps:
        cp = c_p[p]
        G_1d[p] = np.array([[cp[m - n] for n in modes] for m in modes], dtype=np.complex128)

    for idx_a, p in enumerate(ps):
        for q in ps[idx_a + 1:]:
            comm_pq = 1.0j * (ch[p] @ ch[q] - ch[q] @ ch[p])  # Hermitian
            W_pq = np.kron(G_1d[p], G_1d[q])
            Gamma_brk += eta * np.kron(W_pq, np.kron(I2, comm_pq))

    Gamma_real = 0.5 * (Gamma_real + Gamma_real.conj().T)
    Gamma_brk = 0.5 * (Gamma_brk + Gamma_brk.conj().T)
    return Gamma_real, Gamma_brk


# ==============================================================================
# 5. Check 2: 2D Weyl Law & Super-Gaussian Omega_G Resolvent Lift
# ==============================================================================

def run_check2_weyl_and_resolvent(k=2, M=6, eps0=1.5, gamma=1.2, tau=0.05):
    print("\n" + "=" * 76)
    print(f"CHECK 2: 2D Weyl Counting Law & Omega_G Resolvent Lift (k={k}, M={M})")
    print("=" * 76)
    ps, L_k, _ = build_active_prime_channels(k)
    d = 2**k - 1
    H, _ = build_bilayer_5A(k, M, eps0=eps0, gamma=gamma, shift=(0.0, 0.0))
    evals = eigvalsh(H)
    abs_e = np.abs(evals)

    weyl_coeff = (L_k**2 / np.pi) * d
    print(f"  Matrix size = {H.shape[0]} x {H.shape[0]}, theoretical Weyl coeff C_k = (L_k^2/pi)(2^k-1) = {weyl_coeff:.4f}")
    # Check Weyl ratio well below Fourier cutoff k_max = 2*pi*M / L_k
    k_max = 2.0 * np.pi * M / L_k
    print(f"  Fourier momentum cutoff k_max = {k_max:.2f}")
    for E in [6.0, 9.0, 12.0, 15.0]:
        if E < 0.85 * k_max:
            N_E = int(np.sum(abs_e <= E))
            ratio = N_E / (E**2)
            print(f"    E = {E:4.1f}: N(|H| <= E) = {N_E:4d}, N/E^2 = {ratio:.4f} "
                  f"(theory {weyl_coeff:.4f}, rel err = {abs(ratio - weyl_coeff)/weyl_coeff:.3%})")

    # Super-Gaussian resolvent lift: Omega_G(R_tau(H)) = (I + tau H^2)^(-tau H^2)
    u = tau * (evals**2)
    r_tau = 1.0 / (1.0 + u)
    omega_num = f_feedback(r_tau)
    omega_exact = np.exp(-u * np.log1p(u))
    lift_err = float(np.max(np.abs(omega_num - omega_exact)))
    print(f"  Super-Gaussian lift max error |Omega_G(R_tau) - (1+u)^(-u)| = {lift_err:.2e}")

    # Trace-norm convergence of Omega_G^n(R_tau) to exact spectral count N(|H| < tau^(-1/2))
    cutoff = 1.0 / np.sqrt(tau)
    exact_count = int(np.sum(abs_e < cutoff))
    x = r_tau.copy()
    print(f"  Resolvent cutoff tau^(-1/2) = {cutoff:.4f}, exact count = {exact_count}")
    for n in range(1, 10):
        x = f_feedback(x)
        tr_val = float(np.sum(x))
        target = (abs_e < cutoff).astype(np.float64)
        s1_err = float(np.sum(np.abs(x - target)))
        if n in (1, 3, 5, 7, 8, 9):
            print(f"    n = {n}: Tr(Omega_G^n(R_tau)) = {tr_val:8.4f}, ||. - Pi_tau||_S1 = {s1_err:.3e}")


# ==============================================================================
# 6. Check 3: Model 5A (Shifted Constant-Tunneling 2D Bilayer)
# ==============================================================================

def run_check3_model5A(k=2, M=5, eps0=2.5, gamma=1.2):
    print("\n" + "=" * 76)
    print(f"CHECK 3: Model 5A — Shifted Constant-Tunneling Bilayer (k={k}, M={M}, eps0={eps0}, gamma={gamma})")
    print("=" * 76)
    ps, L_k, _ = build_active_prime_channels(k)

    # 3a. Verify exact gap capping at (0,0) and glide-chiral symmetry at all 3 half-period points
    sym_pts = [
        ("(0, 0) [aligned]", (0.0, 0.0)),
        ("(L_k/2, 0)", (0.5 * L_k, 0.0)),
        ("(0, L_k/2)", (0.0, 0.5 * L_k)),
        ("(L_k/2, L_k/2)", (0.5 * L_k, 0.5 * L_k)),
    ]
    gap_aligned = None
    for label, sh in sym_pts:
        H, D_plus = build_bilayer_5A(k, M, eps0=eps0, gamma=gamma, shift=sh)
        evals = eigvalsh(H)
        gap = float(np.min(np.abs(evals)))
        asym = chiral_asymmetry(evals)
        r_val = mean_spacing_ratio(evals[evals > 0])
        if sh == (0.0, 0.0):
            gap_aligned = gap
            d_min = float(np.min(np.abs(eigvalsh(D_plus))))
            pred_gap = np.sqrt(d_min**2 + gamma**2)
            print(f"  {label:18s}: min|E| = {gap:.6f} (exact sqrt(d_min^2+g^2)={pred_gap:.6f}), "
                  f"chiral asym = {asym:.2e}, <r>_+ = {r_val:.4f}")
        else:
            print(f"  {label:18s}: min|E| = {gap:.6f}, chiral asym = {asym:.2e}, <r>_+ = {r_val:.4f}")

    # 3b. Scan 2D shift plane (Delta y_1, Delta y_2) in [0, L_k/2]^2 (coarse 7x7 grid)
    n_scan = 7
    grid = np.linspace(0.0, 0.5 * L_k, n_scan)
    best_gap = 1e9
    best_pt = None
    best_asym = 0.0
    best_r = 0.0
    for dy1 in grid:
        for dy2 in grid:
            if dy1 == 0.0 and dy2 == 0.0:
                continue
            H, _ = build_bilayer_5A(k, M, eps0=eps0, gamma=gamma, shift=(dy1, dy2))
            evals = eigvalsh(H)
            gap = float(np.min(np.abs(evals)))
            if gap < best_gap:
                best_gap = gap
                best_pt = (dy1, dy2)
                best_asym = chiral_asymmetry(evals)
                best_r = mean_spacing_ratio(evals[evals > 0])

    contrast = gap_aligned / max(best_gap, 1e-15)
    print(f"  2D Shift Scan ({n_scan}x{n_scan} on [0, L_k/2]^2):")
    print(f"    Strongest pinch at (dy1, dy2) = ({best_pt[0]:.4f}, {best_pt[1]:.4f}):")
    print(f"    min|E| = {best_gap:.6f} (contrast {contrast:.1f}x vs aligned {gap_aligned:.4f}), "
          f"chiral asym = {best_asym:.4f}, <r>_+ = {best_r:.4f}")


# ==============================================================================
# 7. Check 4: Model 5B (Prime-Moire Spatially Modulated 2D Bilayer)
# ==============================================================================

def run_check4_model5B(k=2, M=5, eps0=2.0):
    print("\n" + "=" * 76)
    print(f"CHECK 4: Model 5B — Prime-Moire Spatially Modulated Bilayer (k={k}, M={M}, eps0={eps0})")
    print("=" * 76)
    D_plus = build_single_layer_2d(k, M, eps0=eps0, shift=(0.0, 0.0))
    N = D_plus.shape[0]

    print("  (a) Real diagonal prime-shear tunneling Gamma_k(y_1, y_2) = gamma sum_p f~_p(y_1 - y_2) C_p:")
    for gamma in [0.0, 0.5, 1.0, 1.5, 2.5, 4.0]:
        G_real, _ = build_moire_tunneling(k, M, gamma=gamma, eta=0.0)
        H = np.block([[D_plus, G_real], [G_real, -D_plus]])
        H = 0.5 * (H + H.conj().T)
        evals = eigvalsh(H)
        gap = float(np.min(np.abs(evals)))
        asym = chiral_asymmetry(evals)
        comm_norm = float(np.linalg.norm(D_plus @ G_real - G_real @ D_plus, 'fro')) / np.sqrt(N)
        r_pos = mean_spacing_ratio(evals[evals > 0])
        print(f"    gamma={gamma:4.1f}: min|E|={gap:.6f}, chiral asym={asym:.2e}, "
              f"||[D,Gamma]||_F/sqrt(N)={comm_norm:7.4f}, <r>_+={r_pos:.4f}")

    print("  (b) Turning on chiral/TRI-breaking prime-commutator term (eta > 0 on tau_y):")
    G_real, _ = build_moire_tunneling(k, M, gamma=2.0, eta=0.0)
    for eta in [0.0, 0.5, 1.5, 3.0]:
        _, G_brk = build_moire_tunneling(k, M, gamma=2.0, eta=eta)
        if G_brk is None:
            off_diag = G_real
        else:
            # tau_x * G_real + tau_y * G_brk => upper-right block is G_real - i * G_brk
            off_diag = G_real - 1.0j * G_brk
        H = np.block([[D_plus, off_diag], [off_diag.conj().T, -D_plus]])
        H = 0.5 * (H + H.conj().T)
        evals = eigvalsh(H)
        gap = float(np.min(np.abs(evals)))
        asym = chiral_asymmetry(evals)
        r_pos = mean_spacing_ratio(evals[evals > 0])
        print(f"    gamma=2.0, eta={eta:3.1f}: min|E|={gap:.6f}, chiral asym={asym:.4f}, <r>_+={r_pos:.4f}")


# ==============================================================================
# 8. Main Driver (includes a fast k=3 verification pass)
# ==============================================================================

if __name__ == "__main__":
    t0 = time.time()
    run_check0_anchor()
    run_check1_yang_mills(eps0=1.5, n_grid=64)
    run_check2_weyl_and_resolvent(k=2, M=6, eps0=1.5, gamma=1.2, tau=0.05)
    run_check3_model5A(k=2, M=5, eps0=2.5, gamma=1.2)
    run_check4_model5B(k=2, M=5, eps0=2.0)

    # Stage k = 3 spot check (d = 7, M = 4 => 2268 x 2268 bilayer matrix)
    print("\n" + "=" * 76)
    print("STAGE k = 3 SPOT CHECK (d = 7, M = 4, bilayer size 2268 x 2268)")
    print("=" * 76)
    run_check3_model5A(k=3, M=4, eps0=2.5, gamma=1.2)
    run_check4_model5B(k=3, M=4, eps0=2.0)

    print(f"\nTotal runtime: {time.time() - t0:.2f} s")
