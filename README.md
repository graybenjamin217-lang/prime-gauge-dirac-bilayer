# Two-Dimensional Dirac Bilayers with Non-Abelian Prime-Channel Gauge Fields on 𝕋²

**Author:** Benjamin Edward Gray (Independent Researcher, Missouri, USA)  
**Contact:** graybenjamin217@gmail.com  
**Preprint (Zenodo):** https://doi.org/10.5281/zenodo.<PAPER_5_ZENODO_DOI>

---

## Overview

This repository contains the standalone IEEE 754 `float64` Python verification suite accompanying Paper 5:

> *Two-Dimensional Dirac Bilayers with Non-Abelian Prime-Channel Gauge Fields on* $`\mathbb{T}^2_{L_k}`$: *Yang–Mills Curvature, Spin-Layer Chiral Symmetry, and Class AIII Spectral Transitions*

Promoting the external bilayer twist of Paper 4 into a genuine second continuous spatial coordinate on the flat primorial torus $`\mathbb{T}^2_{L_k} = (\mathbb{R}/L_k\mathbb{Z})^2`$ ($`L_k = \ln N_k`$), these scripts verify:

1. **Active-Fiber Anchor & Pure Non-Abelian Curvature:** Exact $`C_p^3 = C_p`$ partial-symmetry check on $`V_{x_0}^{\mathrm{act}}`$, identically vanishing Abelian curl and Abelian flux ($`\mathrm{Tr}(F_{12}) \equiv 0`$), and strictly positive Euclidean Yang–Mills action $`S_{\mathrm{YM}}[A] > 0`$ for $`k = 2, 3, 4`$.
2. **2D Weyl Law & Ω̂_G Resolvent Lift:** Verification of $`N(\lvert\mathcal{H}_k^{\mathrm{bi}}\rvert \le E) = \frac{L_k^2}{\pi}(2^k - 1)E^2 + O(E)`$ and trace-norm convergence of $`\hat{\Omega}_G^{\circ n}(\hat{R}_\tau)`$ to the exact spectral projection $`\Pi_{\tau,k}`$.
3. **Class AIII Symmetry Table & σ_z Mass Control:** Machine-precision verification of $`\mathcal{T}`$-invariance on $`\mathcal{D}_{\mathrm{free}}`$, $`\mathcal{T}`$-oddness of $`A_\mu`$ (Class AIII assignment), exact spin-layer chiral symmetry $`\{\Sigma_{\mathrm{ch}}, H_k^{\mathrm{bi}}\} = 0`$, explicit $`\sigma_z`$ mass breaking, and $`\mathbb{Z}_2`$ parity splitting/hybridization ($`P = \tau_x \otimes \sigma_z`$).
4. **Models 5A & 5B and Basis Convergence (M = 4 → 5 → 6):** Converged $`9.69\times`$ 2D shift-pinch contrast in Model 5A and fixed-window Chiral GUE lock-in ($`\langle r \rangle_{[2, 7.5]} = 0.5917`$ vs. Poisson $`0.3861`$ at $`\eta = 0`$) in Model 5B through matrix dimension $`N = 4,732`$ at $`k = 3`$.

---

## Repository Contents & Table Mapping

| File | Description | Manuscript Tables |
| :--- | :--- | :--- |
| `paper5_2d_bilayer.py` | Active-fiber anchor, Yang–Mills curvature $`S_{\mathrm{YM}}[A]`$, 2D Weyl law, $`\hat{\Omega}_G`$ lift, baseline Models 5A & 5B ($`k = 2, 3`$). | Tables 1, 2, 4, 5 |
| `paper5_refinement.py` | Exact $`\Sigma_{\mathrm{ch}}`$ verification, $`\sigma_z`$ Dirac-mass control, asymmetric prime axes $`h_p(y_2) = \tilde{f}_p(y_2 + L_k/p)`$. | Tables 3, 4, 5 |
| `paper5_convergence.py` | Exact Class AIII symmetry table ($`\mathcal{T}, \Sigma_{\mathrm{ch}}, P`$) and $`k = 3`$ Fourier-cutoff convergence ($`M = 4, 5, 6`$). | Tables 3, 4, 5, 6 |
| `test_paper5.py` | Unit test suite verifying all five core Paper 5 numerical invariants. | — |
| `requirements.txt` | Minimal Python dependencies (`numpy`, `scipy`). | — |
| `CITATION.cff` | Machine-readable citation metadata. | — |

---

## Quick Start

```bash
pip install -r requirements.txt

python paper5_2d_bilayer.py
python paper5_refinement.py
python paper5_convergence.py
python test_paper5.py
