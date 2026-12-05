# Upper and Lower Bounds for the Real Tensor Rank of Cayley–Dickson Multiplication

**Author:** Jagrit Vats (Independent Researcher, Bengaluru, India · [ORCID 0009-0007-6256-031X](https://orcid.org/0009-0007-6256-031X) · [github.com/jagritvats](https://github.com/jagritvats))  
**Repository:** [github.com/jagritvats/cayley-dickson-tensor-rank](https://github.com/jagritvats/cayley-dickson-tensor-rank)  
**Archive:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24866756.svg)](https://doi.org/10.5281/zenodo.24866756) (v1.1.0)

This repository contains the verification code and manuscript for *"Upper and Lower Bounds for the Real Tensor Rank of Cayley–Dickson Multiplication via $\mathbb{Z}_2^k$-Equivariant Krawczyk Certification"* (`paper.tex`). Theorem numbers below follow `paper.tex`.

---

## Summary of proved results

| Algebra / Tensor | $n$ | Lower bound | Upper bound | Comparison | Basis |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Cayley–Dickson $\mathbb{A}_k$ ($k \ge 2$)** | $2^k$ | $R_{\mathbb{R}}(T_{\mathbb{A}_k}) \ge 2n$ (Thm 3.2) | — | Unital peeling gives $2n - 1$; proof uses neither associativity nor alternativity | Analytic proof in `paper.tex`; the identities it uses are checked in exact integer arithmetic for $n = 2, 4, 8, 16, 32$ |
| **Sedenions $\mathbb{S} = \mathbb{A}_4$** | 16 | $\ge 32$ | $\le 90$ (Thm 5.1) | Lemley 160, Cariow–Cariowa 120, Jain+CD baseline 100* | Exact $\mathbb{Z}_2^3$ invariance + interval Krawczyk proof ($\kappa \le 2.42 \times 10^{-11}$) |
| **Trigintaduonions $\mathbb{T} = \mathbb{A}_5$** | 32 | $\ge 64$ | $\le 352$ (Thm 5.2) | Cariow–Cariowa 498, Lemley 454, Jain+CD baseline 400* | Exact $\mathbb{Z}_2^5$ invariance + interval Krawczyk proof ($\kappa \le 2.43 \times 10^{-11}$) |
| **Octonions $\mathbb{O} = \mathbb{A}_3$** | 8 | $\ge 18$ (Jain) | $\le 25$ (Thm 5.5) | Matches Jain 2026 ($\le 25$); independent re-check | Interval Krawczyk proof ($\kappa \le 1.47 \times 10^{-11}$) |

\*"Jain+CD" is a baseline constructed in the paper by applying the Cayley–Dickson doubling formula to Jain's rank-25 octonion decomposition ($4 \times 25 = 100$, $16 \times 25 = 400$). It is not a published bound.

For $k \ge 6$ ($n \ge 64$), Lemley's uniform $O(n \log n)$ construction (arXiv:2609.11588, $\le (36k - 69)2^{k-3} + 10$, e.g. $\le 1{,}186$ at $n = 64$) gives the best upper bound we know.

On the lower bound: numerical experiments (Remark 3.3) indicate that the $t \ge 2$ step of the argument is tight for generic $H_k$-avoiding pencils when $k \ge 5$, so the method itself cannot give more than $2n$ there. This is not a claim that $R_{\mathbb{R}}(T_{\mathbb{A}_k}) \ge 2n$ is sharp.

## Numerical observations (not certified)

These are reported in the paper as observations only. They are not proved bounds.

- **$M_2(\mathbb{C})/\mathbb{R}$, rank 20 (Remark 6.2).** A $\mathbb{Z}_2^2$-equivariant rank-20 candidate for $2 \times 2$ complex matrix multiplication over $\mathbb{R}$ (Gauss ⊗ Strassen gives 21). The verifier checks only that the outward-rounded residual at a rational point is $< 10^{-149}$ on the 128 orbit-representative equations (the other entries follow by $G_4$-invariance); a small residual at one point does not prove that an exact decomposition exists. The Jacobian is rank-deficient ($\operatorname{rank} J_{\mathrm{eq}} = 102 < 128$), so no Krawczyk existence proof applies. Theorem 6.1 (the exact 4-tensor characterization of conjugate-paired algorithms) is proved analytically.
- **Octonions with $\mathbb{Z}_2^2$ symmetry (Remark 5.6).** Floating-point searches with a $6 \cdot 4 + 1$ orbit ansatz converged to residual $\approx 7 \times 10^{-15}$. These decompositions are not in the witness bundle and are not certified.

---

## Verification

```bash
pip install -r requirements.txt
python -I -B -W error certify_bounds.py
```

The script exits with a nonzero status if any check fails. Proof checks raise explicitly rather than using `assert`, so they also run under `python -O`. A full run takes about 3 minutes on a desktop CPU.

What the script checks:
- **Lemma 3.1 and Theorem 3.2:** exact integer verification, for $n \in \{2, 4, 8, 16, 32\}$, of the identities used in the proof (left-multiplication skew-symmetry, the involution anti-automorphism, the anticommutation identities and the skew block structure). The bound $R_{\mathbb{R}}(T_{\mathbb{A}_k}) \ge 2n$ for all $k \ge 2$ is the analytic proof in `paper.tex`. The script does not compute it.
- **Theorems 5.1, 5.2 and 5.5:** exact integer verification that the sign-flip group $G$ is closed, that $T_{\mathbb{A}_k}$ is $G$-invariant on all $n^3$ entries, and that every orbit block (including the non-free size-2 block in Theorem 5.1) is $G$-invariant. The residual is evaluated at each orbit representative as the explicit sum of all $r$ rank-1 terms, so the reduction needs only $G$-invariance (paper, Remark 4.2). This is followed by a Krawczyk existence proof in 90-digit outward-rounded `mpmath.iv` and exact big-integer arithmetic. Floating point (LU, matrix inverse) is used only to build the rational midpoint $x_{\mathrm{mid}}$ and preconditioner $Y$, and these are not trusted. The inclusion test is $\delta + \kappa(\rho + w) < \rho$, where $w$ bounds the width of the interval enclosing the rational midpoint.
- **Remark 6.2:** the residual bound for the rank-20 $M_2(\mathbb{C})/\mathbb{R}$ candidate only.

No Lean or other proof-assistant formalization is claimed.

---

## Contents

- `paper.tex`: LaTeX manuscript
- `certify_bounds.py`: standalone exact-integer and interval Krawczyk verifier
- `witness_bundle.py`: compressed exact-rational seed data for the decompositions
- `colab_cayley_dickson_gpu_accelerator.ipynb`: **exploratory** GPU search notebook. It is not part of the certification and ships without outputs. Its lower-rank configurations (e.g. rank 344 for $\mathbb{T}$, 88 for $\mathbb{S}$) have not been run and are untested.
- `.github/workflows/verify.yml`: CI that runs `python -I -B -W error certify_bounds.py`
- `CITATION.cff`, `.zenodo.json`, `LICENSE`, `requirements.txt`, `.gitignore`: metadata

## Citation

See `CITATION.cff`.
