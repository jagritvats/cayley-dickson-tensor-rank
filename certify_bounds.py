"""
Standalone verifier for the computer-assisted results in paper.tex.
Run with: python -I -B -W error certify_bounds.py   (exits nonzero on any failed check)

Theorem/lemma numbers refer to paper.tex. Floating point is used only to construct
candidate midpoints and preconditioners; every inequality used in a proof is checked
in exact integer arithmetic or outward-rounded mpmath.iv interval arithmetic.

  Lemma 3.1 / Theorem 3.2 (R_R(T_{A_k}) >= 2n for k >= 2):
    Exact integer check, for n = 2, 4, 8, 16, 32, of the structural identities used in the proof:
      L_{e_0} = I_n,  L_{e_j}^T = -L_{e_j} (j >= 1),  (xy)* = y* x*,
      L_{e_{n/2}}^T L_{e_{n/2}} = I_n,  L_{e_{n/2}}^T L_{e_j} + L_{e_j}^T L_{e_{n/2}} = 0 (j != n/2),
      Q^T L_{e_{n/2}} Q = J_0,  Q^T L_{e_j} Q = [[P1, P2], [P2, -P1]] with P1^T=-P1, P2^T=-P2.
    The bound R_R(T_{A_k}) >= 2n itself is the analytic proof of Theorem 3.2 (all k >= 2);
    this script only checks the identities it relies on for n <= 32.

  Theorem 5.1 (R_R(T_S) <= 90, sedenions):
    Exact integer check of Z_2^3 invariance on all 16^3 = 4,096 entries and all orbit blocks,
    followed by an interval Krawczyk existence proof.

  Theorem 5.2 (R_R(T_T) <= 352, trigintaduonions):
    Exact integer check of Z_2^5 invariance on all 32^3 = 32,768 entries and all orbit blocks,
    followed by an interval Krawczyk existence proof.

  Theorem 5.5 (R_R(T_O) <= 25, octonions; matches Jain, arXiv:2608.16649):
    Independent interval Krawczyk existence proof on all 512 entries.

  Remark 6.2 (numerical observation, NOT a certified bound):
    Rank-20 Z_2^2-equivariant candidate for M_2(C)/R. Only an outward-rounded residual bound at a
    rational point is checked; the Jacobian is rank-deficient (102 < 128), so no existence proof is given.
"""
import time
import numpy as np
from scipy.linalg import lu_factor, lu_solve
import mpmath as mp
from mpmath import iv

import importlib.util
import pathlib


def _load_bundle_module():
    # Load witness_bundle.py from this script's directory by explicit path, so the verifier also
    # runs under `python -I` (isolated mode does not put the script directory on sys.path).
    path = pathlib.Path(__file__).resolve().parent / "witness_bundle.py"
    spec = importlib.util.spec_from_file_location("witness_bundle", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


load_witness_bundle = _load_bundle_module().load_witness_bundle


class VerificationError(Exception):
    """Raised when a proof check fails (explicit raise, so `python -O` cannot skip it)."""


def fail(msg):
    raise VerificationError(msg)

# ==================== EXACT INTEGER TENSOR CONSTRUCTORS ====================

def cayley_dickson_int(T_sub):
    n = len(T_sub)
    conj = [1] + [-1] * (n - 1)
    T = [[[0] * (2 * n) for _ in range(2 * n)] for _ in range(2 * n)]
    for a in range(n):
        for b in range(n):
            for c in range(n):
                v = T_sub[a][b][c]
                if v == 0:
                    continue
                T[a][b][c] += v
                T[n + b][n + a][c] += -conj[a] * v
                T[b][n + a][n + c] += v
                T[n + a][b][n + c] += conj[b] * v
    return T

def build_cd_tower_int():
    T_R = [[[1]]]
    T_C = cayley_dickson_int(T_R)
    T_H = cayley_dickson_int(T_C)
    T_O = cayley_dickson_int(T_H)
    T_S = cayley_dickson_int(T_O)
    T_T = cayley_dickson_int(T_S)
    return {2: T_C, 4: T_H, 8: T_O, 16: T_S, 32: T_T}

def build_M2C_int():
    T = [[[0] * 8 for _ in range(8)] for _ in range(8)]
    def idx(r, c, q): return (r * 2 + c) * 2 + q
    for i in range(2):
        for k in range(2):
            for j in range(2):
                T[idx(i, k, 0)][idx(k, j, 0)][idx(i, j, 0)] += 1
                T[idx(i, k, 1)][idx(k, j, 1)][idx(i, j, 0)] -= 1
                T[idx(i, k, 0)][idx(k, j, 1)][idx(i, j, 1)] += 1
                T[idx(i, k, 1)][idx(k, j, 0)][idx(i, j, 1)] += 1
    return T

# ==================== EXACT INTEGER GROUP & ORBIT UTILITIES ====================

def gen_z2k_sign_group_int(dim, n_bits):
    # Automorphism group G = Z_2^{n_bits} flipping sign of e_i whenever bit b of i is 1 (for b in 0..n_bits-1)
    grp = []
    for mask in range(1 << n_bits):
        mat = [[0] * dim for _ in range(dim)]
        for i in range(dim):
            # Parity of (i & mask)
            bits = i & mask
            par = 0
            while bits:
                par ^= (bits & 1)
                bits >>= 1
            mat[i][i] = -1 if par else 1
        grp.append(mat)
    return grp

def verify_and_extract_reps_int(T_int, grp_int):
    d = len(T_int)
    G = len(grp_int)
    perm = [[0] * d for _ in range(G)]
    sgn = [[0] * d for _ in range(G)]
    for gi in range(G):
        for col in range(d):
            nz = [(row, grp_int[gi][row][col]) for row in range(d) if grp_int[gi][row][col] != 0]
            if not (len(nz) == 1 and nz[0][1] in (-1, 1)):
                fail('check failed: len(nz) == 1 and nz[0][1] in (-1, 1)')
            perm[gi][col] = nz[0][0]
            sgn[gi][col] = nz[0][1]
    # Exact integer invariance check on ALL d^3 entries!
    for gi in range(G):
        pg, sg = perm[gi], sgn[gi]
        for a in range(d):
            pa, sa = pg[a], sg[a]
            for b in range(d):
                pb, sb = pg[b], sg[b]
                sab = sa * sb
                for c in range(d):
                    if not (T_int[a][b][c] == sab * sg[c] * T_int[pa][pb][pg[c]]):
                        fail(f"Not G-invariant at ({a},{b},{c})")
    visited = [[[False] * d for _ in range(d)] for _ in range(d)]
    reps = []
    for a in range(d):
        for b in range(d):
            for c in range(d):
                if visited[a][b][c]:
                    continue
                vanishes = False
                for gi in range(G):
                    a2, b2, c2 = perm[gi][a], perm[gi][b], perm[gi][c]
                    visited[a2][b2][c2] = True
                    if a2 == a and b2 == b and c2 == c and sgn[gi][a] * sgn[gi][b] * sgn[gi][c] == -1:
                        vanishes = True
                if vanishes:
                    if not (T_int[a][b][c] == 0):
                        fail('check failed: T_int[a][b][c] == 0')
                else:
                    reps.append((a, b, c))
    return reps

def iv_hi(z):
    lo, hi = z._mpi_
    return max(abs(mp.mpf(lo)), abs(mp.mpf(hi)))

def iv_mid_int(z, scale):
    lo, hi = z._mpi_
    m = (mp.mpf(lo) + mp.mpf(hi)) / 2
    return int(mp.nint(m * scale))

# ==================== LEMMA 3.1 / THEOREM 3.2: IDENTITIES USED IN THE LOWER-BOUND PROOF ====================

def check_lower_bound_identities(tower):
    print("\n=== Lemma 3.1 / Theorem 3.2: exact integer check of the identities used in the proof of R_R(T_{A_k}) >= 2n ===")
    for n in [2, 4, 8, 16, 32]:
        T = tower[n]
        # Build exact integer left-multiplication matrices L[a][c][b] = T[a][b][c] (so (e_a * y)_c = sum_b L[a][c][b] y_b)
        L = [[[T[a][b][c] for b in range(n)] for c in range(n)] for a in range(n)]
        # 1. Verify L[0] == I_n
        for r in range(n):
            for c in range(n):
                if not (L[0][r][c] == (1 if r == c else 0)):
                    fail('check failed: L[0][r][c] == (1 if r == c else 0)')
        # 2. Verify L[j]^T == -L[j] for all j >= 1 (skew-symmetry of purely imaginary multiplication)
        for j in range(1, n):
            for r in range(n):
                for c in range(n):
                    if not (L[j][r][c] == -L[j][c][r]):
                        fail('check failed: L[j][r][c] == -L[j][c][r]')
        # 3. Verify involution anti-automorphism (e_a * e_b)* = e_b* * e_a*
        conj = [1] + [-1] * (n - 1)
        for a in range(n):
            for b in range(n):
                for c in range(n):
                    if not (conj[c] * T[a][b][c] == conj[b] * conj[a] * T[b][a][c]):
                        fail('check failed: conj[c] * T[a][b][c] == conj[b] * conj[a] * T[b][a][c]')
        # 4. Verify L[half]^T L[half] == I_n and L[half]^T L[j] + L[j]^T L[half] == 0 for all j != half!
        half = n // 2
        for r in range(n):
            for c in range(n):
                dot = sum(L[half][k][r] * L[half][k][c] for k in range(n))
                if not (dot == (1 if r == c else 0)):
                    fail('check failed: dot == (1 if r == c else 0)')
        for j in range(n):
            if j == half:
                continue
            for r in range(n):
                for c in range(n):
                    anti = sum(L[half][k][r] * L[j][k][c] + L[j][k][r] * L[half][k][c] for k in range(n))
                    if not (anti == 0):
                        fail('check failed: anti == 0')
        # 5. For k >= 2 (n >= 4, m = half even): verify exact integer block structure under Q = diag(I_m, C_m):
        #    Q^T L[half] Q == [[0, -I_m], [I_m, 0]] and for every j in H_k (j not in {0, half}),
        #    A' = Q^T L[j] Q has form [[P1, P2], [P2, -P1]] with P1^T = -P1 and P2^T = -P2!
        if n >= 4:
            if not (half % 2 == 0):
                fail('check failed: half % 2 == 0')
            q_diag = [1] * half + [1] + [-1] * (half - 1)
            for r in range(n):
                for c in range(n):
                    val = q_diag[r] * L[half][r][c] * q_diag[c]
                    exp = -1 if (r < half and c == r + half) else (1 if (r >= half and c == r - half) else 0)
                    if not (val == exp):
                        fail('check failed: val == exp')
            for j in range(1, n):
                if j == half:
                    continue
                Ap = [[q_diag[r] * L[j][r][c] * q_diag[c] for c in range(n)] for r in range(n)]
                for r in range(half):
                    for c in range(half):
                        p1 = Ap[r][c]
                        p2 = Ap[r][c + half]
                        if not (Ap[r + half][c] == p2):
                            fail('check failed: Ap[r + half][c] == p2')
                        if not (Ap[r + half][c + half] == -p1):
                            fail('check failed: Ap[r + half][c + half] == -p1')
                        if not (Ap[c][r] == -p1):
                            fail('check failed: Ap[c][r] == -p1')
                        if not (Ap[c][r + half] == -p2):
                            fail('check failed: Ap[c][r + half] == -p2')
            print(f"  [PASS] n={n:2d}: Lemma 3.1 identities and skew block structure (m={half} even) hold exactly;"
                  f" R_R >= {2 * n} then follows from the proof of Theorem 3.2 (not computed here)")
        else:
            print(f"  [PASS] n={n:2d}: Lemma 3.1 identities hold exactly (Theorem 3.2 needs k >= 2;"
                  f" R_R(T_C) = 3 is classical and is not checked by this script)")
    print("  Identities checked in exact integer arithmetic for n in {2, 4, 8, 16, 32}.")

def verify_group_and_orbits_int(grp_int, orbit_blocks_int):
    """Exact integer verification that grp_int is a closed matrix group containing I_d
    and that every orbit block in orbit_blocks_int is algebraically G-invariant for ALL parameters."""
    d = len(grp_int[0])
    def mat_mul(A, B):
        return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(d)) for j in range(len(B[0]))) for i in range(d))
    grp_set = {tuple(tuple(row) for row in g) for g in grp_int}
    I_d = tuple(tuple(1 if i == j else 0 for j in range(d)) for i in range(d))
    if not (I_d in grp_set):
        fail("Group does not contain identity matrix")
    for g1 in grp_int:
        for g2 in grp_int:
            if not (mat_mul(g1, g2) in grp_set):
                fail("Group is not closed under multiplication")
    for idx_orb, (Hm_int, Bu_int, Bv_int, Bw_int) in enumerate(orbit_blocks_int):
        base_triples = sorted(
            (mat_mul(h, Bu_int), mat_mul(h, Bv_int), mat_mul(h, Bw_int))
            for h in Hm_int
        )
        for g in grp_int:
            shifted = sorted(
                (mat_mul(g, t[0]), mat_mul(g, t[1]), mat_mul(g, t[2]))
                for t in base_triples
            )
            if not (shifted == base_triples):
                fail(f"Orbit block {idx_orb} is NOT G-invariant!")

# ==================== EQUIVARIANT INTERVAL KRAWCZYK ENGINE ====================

def verify_equivariant_krawczyk(name, T_int, grp_int, orbit_blocks_int, cert_seed, dps=90):
    t0 = time.time()
    d = len(T_int)
    G = len(grp_int)
    verify_group_and_orbits_int(grp_int, orbit_blocks_int)
    reps = verify_and_extract_reps_int(T_int, grp_int)
    T_reps_int = [T_int[a][b][c] for a, b, c in reps]
    M = len(reps)

    n_orb = len(orbit_blocks_int)
    offsets = []
    P = 0
    total_rank = 0
    orb_sparse = []
    orb_float = []
    reps_np = np.array(reps, dtype=np.int32)
    ra, rb, rc = reps_np[:, 0], reps_np[:, 1], reps_np[:, 2]

    for (Hm_int, Bu_int, Bv_int, Bw_int) in orbit_blocks_int:
        os_sz = len(Hm_int)
        total_rank += os_sz
        du, dv, dw = len(Bu_int[0]), len(Bv_int[0]), len(Bw_int[0])
        offsets.append((P, P + du, P + du + dv, P + du + dv + dw))
        P += du + dv + dw

        # Exact integer matrix product Hm[h] @ B -> sparse list
        def mul_sparse(Hm, B):
            dk = len(B[0])
            res = []
            for h in range(len(Hm)):
                h_list = []
                for coord in range(d):
                    nz = []
                    for k in range(dk):
                        val = sum(Hm[h][coord][j] * B[j][k] for j in range(d))
                        if val != 0:
                            nz.append((k, val))
                    h_list.append(nz)
                res.append(h_list)
            return res

        orb_sparse.append((os_sz, mul_sparse(Hm_int, Bu_int), mul_sparse(Hm_int, Bv_int), mul_sparse(Hm_int, Bw_int)))
        Hm_f = np.array(Hm_int, dtype=np.float64)
        Bu_f = np.array(Bu_int, dtype=np.float64)
        Bv_f = np.array(Bv_int, dtype=np.float64)
        Bw_f = np.array(Bw_int, dtype=np.float64)
        Hu = np.einsum("hij,jk->hik", Hm_f, Bu_f)
        Hv = np.einsum("hij,jk->hik", Hm_f, Bv_f)
        Hw = np.einsum("hij,jk->hik", Hm_f, Bw_f)
        orb_float.append((Hu[:, ra, :], Hv[:, rb, :], Hw[:, rc, :]))

    if not (total_rank == cert_seed["rank"]):
        fail('check failed: total_rank == cert_seed["rank"]')
    active_cols = cert_seed["active_cols"]
    frozen_cols = cert_seed["frozen_cols"]
    frozen_vals = {int(k): tuple(v) for k, v in cert_seed["frozen_vals"].items()}
    if not (len(active_cols) == M and len(active_cols) + len(frozen_cols) == P):
        fail('check failed: len(active_cols) == M and len(active_cols) + len(frozen_cols) == P')

    def build_J_float(xv):
        J = np.zeros((M, P), dtype=np.float64)
        for s in range(n_orb):
            p0, p1, p2, p3 = offsets[s]
            u, v, w = xv[p0:p1], xv[p1:p2], xv[p2:p3]
            Hu_a, Hv_b, Hw_c = orb_float[s]
            ua = np.einsum("hmk,k->hm", Hu_a, u)
            vb = np.einsum("hmk,k->hm", Hv_b, v)
            wc = np.einsum("hmk,k->hm", Hw_c, w)
            J[:, p0:p1] = np.einsum("hm,hmk->mk", vb * wc, Hu_a)
            J[:, p1:p2] = np.einsum("hm,hmk->mk", ua * wc, Hv_b)
            J[:, p2:p3] = np.einsum("hm,hmk->mk", ua * vb, Hw_c)
        return J

    def eval_F_generic(xv, zero_val):
        res = [zero_val - T_reps_int[m] for m in range(M)]
        for s in range(n_orb):
            p0, p1, p2, p3 = offsets[s]
            u = xv[p0:p1]; v = xv[p1:p2]; w = xv[p2:p3]
            os_sz, Hu_s, Hv_s, Hw_s = orb_sparse[s]
            for h in range(os_sz):
                uh = [zero_val] * d; vh = [zero_val] * d; wh = [zero_val] * d
                Hu_h, Hv_h, Hw_h = Hu_s[h], Hv_s[h], Hw_s[h]
                for c in range(d):
                    acc = zero_val
                    for k, cf in Hu_h[c]: acc = acc + cf * u[k]
                    uh[c] = acc
                    acc = zero_val
                    for k, cf in Hv_h[c]: acc = acc + cf * v[k]
                    vh[c] = acc
                    acc = zero_val
                    for k, cf in Hw_h[c]: acc = acc + cf * w[k]
                    wh[c] = acc
                for m, (a, b, c) in enumerate(reps):
                    res[m] = res[m] + (uh[a] * vh[b]) * wh[c]
        return res

    # Step 1 (refinement helper only; its output is not trusted by the proof below):
    # Refine 14-digit seed to 65 digits to construct exact rational midpoint x_mid (scale 10^50) and exact rational Y (scale 10^16)
    mp.mp.dps = dps
    seed_scale = 10 ** cert_seed["seed_scale_pow10"]
    x_mp = [mp.mpf(0)] * P
    for c, (num, den) in frozen_vals.items():
        x_mp[c] = mp.mpf(num) / mp.mpf(den)
    for jcol, col in enumerate(active_cols):
        x_mp[col] = mp.mpf(cert_seed["seed_nums"][jcol]) / mp.mpf(seed_scale)

    xf = np.array([float(z) for z in x_mp])
    lu_fac = lu_factor(build_J_float(xf)[:, active_cols])
    for it in range(14):
        Fv = eval_F_generic(x_mp, mp.mpf(0))
        mf = max(abs(z) for z in Fv)
        if mf < mp.mpf("1e-62"):
            break
        f_sc = np.array([float(z / mf) for z in Fv], dtype=np.float64)
        dx_sc = lu_solve(lu_fac, f_sc)
        for jcol, col in enumerate(active_cols):
            x_mp[col] -= mf * mp.mpf(float(dx_sc[jcol]))

    SCALE_INT = 10 ** 50
    active_nums = [int(mp.nint(x_mp[col] * SCALE_INT)) for col in active_cols]
    xf = np.array([float(z) for z in x_mp])
    Y_f = np.linalg.inv(build_J_float(xf)[:, active_cols])
    Y_SCALE = 10 ** 16
    Y_int = [[int(round(Y_f[i, j] * Y_SCALE)) for j in range(M)] for i in range(M)]

    # ==================== KRAWCZYK PROOF (interval / exact integer only) ====================
    # Every arithmetic operation below uses outward-rounded mpmath.iv or exact Python big integers.
    iv.dps = dps
    rho_iv = iv.mpf(1) / iv.mpf(10 ** 25)
    pm_rho_iv = iv.mpf([-1, 1]) * rho_iv
    x_iv = [iv.mpf(0)] * P
    x_mid_iv = [iv.mpf(0)] * P
    for c, (num, den) in frozen_vals.items():
        v = iv.mpf(num) / iv.mpf(den)
        x_iv[c] = v; x_mid_iv[c] = v
    for jcol, col in enumerate(active_cols):
        mv = iv.mpf(active_nums[jcol]) / iv.mpf(SCALE_INT)
        x_mid_iv[col] = mv
        x_iv[col] = mv + pm_rho_iv

    G_mid_iv = eval_F_generic(x_mid_iv, iv.mpf(0))
    delta_hi_list = []
    Y_inf_int = 0
    Y_scale_iv = iv.mpf(Y_SCALE)
    for i in range(M):
        Yi = Y_int[i]
        acc = iv.mpf(0); rsum = 0
        for j in range(M):
            yij = Yi[j]; rsum += abs(yij)
            if yij: acc += yij * G_mid_iv[j]
        if rsum > Y_inf_int: Y_inf_int = rsum
        delta_hi_list.append(abs(acc / Y_scale_iv).b)
    delta_iv = iv.mpf([0, max(delta_hi_list)])
    Y_inf_iv = iv.mpf(Y_inf_int) / Y_scale_iv

    active_map = {col: jcol for jcol, col in enumerate(active_cols)}
    D_SCALE = 10 ** 22
    D_scale_iv = iv.mpf(D_SCALE)
    DG_cols_iv = [{} for _ in range(M)]
    DG_cols_mid = [{} for _ in range(M)]

    def add_iv(dct, row, val):
        if row in dct: dct[row] = dct[row] + val
        else: dct[row] = val

    for s in range(n_orb):
        p0, p1, p2, p3 = offsets[s]
        u_i, v_i, w_i = x_iv[p0:p1], x_iv[p1:p2], x_iv[p2:p3]
        u_m, v_m, w_m = x_mid_iv[p0:p1], x_mid_iv[p1:p2], x_mid_iv[p2:p3]
        os_sz, Hu_s, Hv_s, Hw_s = orb_sparse[s]
        for h in range(os_sz):
            Hu_h, Hv_h, Hw_h = Hu_s[h], Hv_s[h], Hw_s[h]
            uh_i = [iv.mpf(0)] * d; vh_i = [iv.mpf(0)] * d; wh_i = [iv.mpf(0)] * d
            uh_m = [iv.mpf(0)] * d; vh_m = [iv.mpf(0)] * d; wh_m = [iv.mpf(0)] * d
            for c in range(d):
                for k, cf in Hu_h[c]:
                    uh_i[c] = uh_i[c] + cf * u_i[k]; uh_m[c] = uh_m[c] + cf * u_m[k]
                for k, cf in Hv_h[c]:
                    vh_i[c] = vh_i[c] + cf * v_i[k]; vh_m[c] = vh_m[c] + cf * v_m[k]
                for k, cf in Hw_h[c]:
                    wh_i[c] = wh_i[c] + cf * w_i[k]; wh_m[c] = wh_m[c] + cf * w_m[k]
            for m, (a, b, c) in enumerate(reps):
                vw_i = vh_i[b] * wh_i[c]; vw_m = vh_m[b] * wh_m[c]
                for k, cf in Hu_h[a]:
                    jc = active_map.get(p0 + k, -1)
                    if jc >= 0:
                        add_iv(DG_cols_iv[jc], m, cf * vw_i)
                        add_iv(DG_cols_mid[jc], m, cf * vw_m)
                uw_i = uh_i[a] * wh_i[c]; uw_m = uh_m[a] * wh_m[c]
                for k, cf in Hv_h[b]:
                    jc = active_map.get(p1 + k, -1)
                    if jc >= 0:
                        add_iv(DG_cols_iv[jc], m, cf * uw_i)
                        add_iv(DG_cols_mid[jc], m, cf * uw_m)
                uv_i = uh_i[a] * vh_i[b]; uv_m = uh_m[a] * vh_m[b]
                for k, cf in Hw_h[c]:
                    jc = active_map.get(p2 + k, -1)
                    if jc >= 0:
                        add_iv(DG_cols_iv[jc], m, cf * uv_i)
                        add_iv(DG_cols_mid[jc], m, cf * uv_m)

    E_row_sum = [iv.mpf(0)] * M
    D_err_row = [iv.mpf(0)] * M
    D_cols_int = []
    for jc in range(M):
        c_int = []
        d_iv, d_mid = DG_cols_iv[jc], DG_cols_mid[jc]
        for row, mv in d_mid.items():
            E_row_sum[row] = E_row_sum[row] + abs(d_iv[row] - mv)
            di = iv_mid_int(mv, D_SCALE)
            D_err_row[row] = D_err_row[row] + abs(mv - iv.mpf(di) / D_scale_iv)
            c_int.append((row, di))
        D_cols_int.append(c_int)

    E_inf_iv = iv.mpf([0, max(z.b for z in E_row_sum)])
    D_err_inf_iv = iv.mpf([0, max(z.b for z in D_err_row)])
    PROD_SCALE = Y_SCALE * D_SCALE
    max_row_res = 0
    for i in range(M):
        Yi = Y_int[i]
        row_sum = 0
        for jc in range(M):
            sv = 0
            for row, dval in D_cols_int[jc]:
                sv += Yi[row] * dval
            row_sum += abs(PROD_SCALE - sv) if i == jc else abs(sv)
        if row_sum > max_row_res:
            max_row_res = row_sum

    iy_mid_iv = iv.mpf(max_row_res) / iv.mpf(PROD_SCALE) + Y_inf_iv * D_err_inf_iv
    ye_bnd_iv = Y_inf_iv * E_inf_iv
    kappa_iv = iy_mid_iv + ye_bnd_iv
    # The exact center c = active_nums / 10^50 is only enclosed by the interval x_mid_iv (width w > 0),
    # and the box x_iv = x_mid_iv + [-rho, rho] satisfies c + [-rho, rho] <= x_iv <= c + [-(rho+w), rho+w].
    # Hence |K(X) - c| <= delta + kappa * (rho + w); requiring this to be < rho gives K(X) in int(X).
    w_hi = max(iv_hi(x_mid_iv[col].b - x_mid_iv[col].a) for col in active_cols)
    w_iv = iv.mpf([0, 2]) * iv.mpf(w_hi)  # factor 2 absorbs any rounding in the mpf conversion above
    krad_iv = delta_iv + kappa_iv * (rho_iv + w_iv)

    if not (kappa_iv.b < mp.mpf("1e-6")):
        fail(f"Contraction failed: kappa={kappa_iv.b}")
    if not (krad_iv.b < rho_iv.a):
        fail(f"Krawczyk inclusion failed: {krad_iv.b} >= {rho_iv.a}")
    print(f"  [PASS] {name}: rank={total_rank}, |G|={G}, M={M}, P={P} (group + all {n_orb} orbit blocks G-invariant)")
    print(f"    ||Y||_inf <= {mp.nstr(iv_hi(Y_inf_iv), 6)}, ||Y*G(x_mid)||_inf <= {mp.nstr(iv_hi(delta_iv), 6)}, kappa <= {mp.nstr(iv_hi(kappa_iv), 6)},"
          f" midpoint width w <= {mp.nstr(iv_hi(w_iv), 4)}, delta + kappa*(rho+w) <= {mp.nstr(iv_hi(krad_iv), 6)} < rho={mp.nstr(mp.mpf(rho_iv._mpi_[0]), 4)} ({time.time()-t0:.1f}s)")
    return True

# ==================== REMARK 6.2: M_2(C)/R RANK-20 NUMERICAL OBSERVATION (NOT CERTIFIED) ====================

def check_m2c_rank20_observation(m2c_seed):
    print("\n=== Remark 6.2 (numerical observation, not a certified bound): M_2(C)/R rank-20 candidate ===")
    T_M2C = build_M2C_int()
    # Exact G4 = <swap, conj> on R^8
    def idx(r, c, q): return (r * 2 + c) * 2 + q
    I8 = [[1 if i == j else 0 for j in range(8)] for i in range(8)]
    g_swap = [[0] * 8 for _ in range(8)]
    for r in range(2):
        for c in range(2):
            for q in range(2):
                g_swap[idx(1 - r, 1 - c, q)][idx(r, c, q)] = 1
    g_conj = [[1 if (i == j and i % 2 == 0) else (-1 if i == j else 0) for j in range(8)] for i in range(8)]
    g_both = [[sum(g_swap[i][k] * g_conj[k][j] for k in range(8)) for j in range(8)] for i in range(8)]
    G4 = [I8, g_swap, g_conj, g_both]
    reps = verify_and_extract_reps_int(T_M2C, G4)
    T_reps = [T_M2C[a][b][c] for a, b, c in reps]
    M = len(reps)
    if not (M == 128):
        fail('check failed: M == 128')

    # Refine 16-digit seed to 155 digits and verify outward-rounded residual < 1e-145!
    mp.mp.dps = 170
    sc = 10 ** m2c_seed["seed_scale_pow10"]
    x_mp = [mp.mpf(n) / mp.mpf(sc) for n in m2c_seed["seed_nums"]]

    def eval_F_m2c(xv, zero_val):
        res = [zero_val - T_reps[m] for m in range(M)]
        for s in range(5):
            u = xv[s*24:s*24+8]; v = xv[s*24+8:s*24+16]; w = xv[s*24+16:s*24+24]
            for h in range(4):
                gh = G4[h]
                uh = [sum((gh[i][j] * u[j] for j in range(8) if gh[i][j]), zero_val) for i in range(8)]
                vh = [sum((gh[i][j] * v[j] for j in range(8) if gh[i][j]), zero_val) for i in range(8)]
                wh = [sum((gh[i][j] * w[j] for j in range(8) if gh[i][j]), zero_val) for i in range(8)]
                for m, (a, b, c) in enumerate(reps):
                    res[m] = res[m] + (uh[a] * vh[b]) * wh[c]
        return res

    # Build float64 pseudoinverse for mixed-precision polish
    xf = np.array([float(z) for z in x_mp])
    G4_np = np.array(G4, dtype=np.float64)
    reps_np = np.array(reps, dtype=np.int32)
    Hu = G4_np[:, reps_np[:, 0], :]; Hv = G4_np[:, reps_np[:, 1], :]; Hw = G4_np[:, reps_np[:, 2], :]
    J = np.zeros((M, 120), dtype=np.float64)
    for s in range(5):
        u, v, w = xf[s*24:s*24+8], xf[s*24+8:s*24+16], xf[s*24+16:s*24+24]
        ua = np.einsum("hmk,k->hm", Hu, u); vb = np.einsum("hmk,k->hm", Hv, v); wc = np.einsum("hmk,k->hm", Hw, w)
        J[:, s*24:s*24+8]     = np.einsum("hm,hmk->mk", vb * wc, Hu)
        J[:, s*24+8:s*24+16]  = np.einsum("hm,hmk->mk", ua * wc, Hv)
        J[:, s*24+16:s*24+24] = np.einsum("hm,hmk->mk", ua * vb, Hw)
    Jpinv = np.linalg.pinv(J, rcond=1e-8)

    for _ in range(13):
        Fv = eval_F_m2c(x_mp, mp.mpf(0))
        mf = max(abs(z) for z in Fv)
        if mf < mp.mpf("1e-152"):
            break
        dx = Jpinv @ np.array([float(z / mf) for z in Fv], dtype=np.float64)
        for i in range(120):
            x_mp[i] -= mf * mp.mpf(float(dx[i]))

    # Outward-rounded mpmath.iv evaluation on the exact 150-digit rational midpoint!
    iv.dps = 170
    S150 = 10 ** 150
    x_iv = [iv.mpf(int(mp.nint(z * S150))) / S150 for z in x_mp]
    F_iv = eval_F_m2c(x_iv, iv.mpf(0))
    max_iv_res = max(iv_hi(z) for z in F_iv)
    if not (max_iv_res < mp.mpf("1e-145")):
        fail(f"M2(C)/R residual too large: {max_iv_res}")
    print(f"  [PASS] M_2(C)/R rank-20 Z_2^2-equivariant candidate: outward-rounded residual at a rational point")
    print(f"    max|F(x)|_inf <= {mp.nstr(max_iv_res, 8)} on the 128 orbit-representative equations (all 512 entries by G_4-invariance).")
    print("    This is a numerical observation only: rank(J_eq) = 102 < 128, so no existence proof is attempted.")

def main():
    t_all = time.time()
    print("========================================================================")
    print("  Cayley-Dickson tensor rank bounds: standalone verifier (see paper.tex)")
    print("========================================================================")
    tower = build_cd_tower_int()
    bundle = load_witness_bundle()

    # Lemma 3.1 / Theorem 3.2: exact integer check of the identities used in the lower-bound proof
    check_lower_bound_identities(tower)

    # Theorem 5.1: equivariant interval Krawczyk proof for sedenions S (rank <= 90)
    print("\n=== Theorem 5.1: interval Krawczyk proof for sedenions, R_R(T_S) <= 90 ===")
    G8_S = gen_z2k_sign_group_int(16, 3)
    I16 = [[1 if i == j else 0 for j in range(16)] for i in range(16)]
    # Fix(g1, g2): indices with bit1==0 and bit2==0 -> {0, 1, 8, 9}
    fix_idx = [0, 1, 8, 9]
    B_fix = [[1 if r == idx else 0 for idx in fix_idx] for r in range(16)]
    # Coset reps of <g1, g2> in <g0, g1, g2>: identity (mask=0) and g0 (mask=1)!
    H2_S = [G8_S[0], G8_S[1]]
    orb_S = [(G8_S, I16, I16, I16)] * 11 + [(H2_S, B_fix, B_fix, B_fix)]
    verify_equivariant_krawczyk("Sedenion_S", tower[16], G8_S, orb_S, bundle["cert_sedenion_90.json"])

    # Theorem 5.2: equivariant interval Krawczyk proof for trigintaduonions T (rank <= 352)
    print("\n=== Theorem 5.2: interval Krawczyk proof for trigintaduonions, R_R(T_T) <= 352 ===")
    G32_T = gen_z2k_sign_group_int(32, 5)
    I32 = [[1 if i == j else 0 for j in range(32)] for i in range(32)]
    orb_T = [(G32_T, I32, I32, I32)] * 11
    verify_equivariant_krawczyk("Trigintaduonion_T", tower[32], G32_T, orb_T, bundle["cert_pathion_352.json"])

    # Theorem 5.5: independent interval Krawczyk proof for octonions O (rank <= 25, matches Jain 2026)
    print("\n=== Theorem 5.5: interval Krawczyk proof for octonions, R_R(T_O) <= 25 (independent re-check) ===")
    G1_O = [[[1 if i == j else 0 for j in range(8)] for i in range(8)]]
    I8 = [[1 if i == j else 0 for j in range(8)] for i in range(8)]
    orb_O = [(G1_O, I8, I8, I8)] * 25
    # Remap block-major column indices (mode*200 + s*8 + coord) to orbit-major (s*24 + mode*8 + coord)
    def remap_o(c):
        mode = c // 200; rem = c % 200; s = rem // 8; coord = rem % 8
        return s * 24 + mode * 8 + coord
    oct_raw = bundle["cert_octonion_25.json"]
    oct_cert = {
        "rank": oct_raw["rank"],
        "active_cols": [remap_o(c) for c in oct_raw["active_cols"]],
        "frozen_cols": [remap_o(c) for c in oct_raw["frozen_cols"]],
        "frozen_vals": {str(remap_o(int(k))): v for k, v in oct_raw["frozen_vals"].items()},
        "seed_scale_pow10": oct_raw["seed_scale_pow10"],
        "seed_nums": oct_raw["seed_nums"],
    }
    verify_equivariant_krawczyk("Octonion_O", tower[8], G1_O, orb_O, oct_cert)

    # Remark 6.2: M_2(C)/R rank-20 numerical observation (not certified)
    check_m2c_rank20_observation(bundle["m2c_rank20"])

    print(f"\n========================================================================")
    print(f"  All checks passed in {time.time()-t_all:.1f}s.")
    print(f"  Computer-assisted upper bounds (interval Krawczyk existence proofs):")
    print(f"    * Sedenions S (n=16):        R_R(T_S) <= 90")
    print(f"    * Trigintaduonions T (n=32): R_R(T_T) <= 352")
    print(f"    * Octonions O (n=8):         R_R(T_O) <= 25  (independent check of Jain, arXiv:2608.16649)")
    print(f"  Lower bound R_R(T_{{A_k}}) >= 2n (k >= 2): analytic proof (Theorem 3.2); identities checked for n <= 32.")
    print(f"  M_2(C)/R rank 20: numerical observation only (Remark 6.2), not certified.")
    print(f"========================================================================")

if __name__ == "__main__":
    main()
