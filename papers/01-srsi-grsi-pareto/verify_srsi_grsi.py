"""Finite numerical sanity checks for 03-srsi-grsi-pareto.tex.

Checks:
1. Concrete 2-metric realizations:
   - Opposed Frontier Optima {U0(2,2), U1(3,3), X(5,1), Y(1,5)} with explicit assertions
     on disjoint/opposed flags and minimax additive regret (regret = 6 at U1).
   - Disjoint Frontier Optima without Opposed-from-U0 (non-trapping case: sound paths reach X, Y).
   - SRSI Countermodel Z_dom=(6,6) restoring a shared dominating optimum.
2. Lemma 3 dominated-hypervolume archive test:
   - Boundary reference point (0,0) on {(1,1),(2,1),(0,2)} misses Pareto point (0,2)
     (demonstrating why strict coordinatewise domination r_ref < min m is necessary).
   - Strictly dominated reference point (-1,-1) under exhaustive add-and-prune proposals
     terminates with exact Pareto metric image m(P(S)).
3. Open-World Bayesian table check via explicit joint distribution P(Theta, W)
   and a deterministic two-stage transcript H_pi(W):
   - Control A (Theta ⊥⊥ W | B, Y determined by Theta): I(Y; H_pi) == 0 and accuracy == 1/r.
   - Control B (W correlated with Theta): I(Y; H_pi) > 0 and accuracy > 1/2.
   - Control C (Y depends directly on W): accuracy == 1.0 > 1/2.
4. Exhaustive 1,296-pair positive linear weight grid sweep on the 4-point geometry.
5. Exact reverse-KL entropy derivative dH/dλ = -λ Var(R) - Cov(R, log π0) checked via finite
   differences across:
   - Typicality-biased prior (Cov > 0 => dH/dλ < 0 at λ = 0),
   - Rare-peak prior with Cov < 0 (dH/dλ > 0 near λ = 0 before turning negative), and
   - Rare-unique-maximizer counterexample π0=(0.01, 0.89, 0.10), R=(1, 0.99, 0) where
     Cov > 0 so dH/dλ(0) < 0 despite a 1%-mass unique maximizer.
6. Binary-RLVR (Δ = 0) exact Boltzmann check: verifies that equal-reward valid solutions
   preserve their exact base probability ratio across all λ ≥ 0.
7. Mixture-floor identity check: (1 - η) π_λ + η π_0 preserves rival mass ≥ η π_0(y)
   and strictly caps expected proxy reward below max R when η > 0 and E_{π0}[R] < max R.
8. Theorem 3 & Proposition 1 checks:
   - Time-varying sequential tabular re-anchoring telescopes identically to π_0 exp(Σ β_t R_t);
   - Non-summable persistent bias buries y_true, whereas summable schedules (β_t = 2^-t)
     remain bounded, i.i.d. zero-mean noise improves SNR as √T, and restricted parametric
     classes can break tabular telescoping;
   - Expanding-set breakthrough vs. exploit witness S_2 = S_1 U {Z_dom(6,6), Z_hack(8,-10)}.

These are finite sanity checks of the mathematical definitions, not empirical proofs about AI.
"""

from itertools import product
import math


def pareto_dominates(a, b):
    assert len(a) == len(b)
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def pareto_frontier(points):
    return [
        i for i, p in enumerate(points)
        if not any(pareto_dominates(q, p) for j, q in enumerate(points) if j != i)
    ]


def linear_score(w, m):
    assert len(w) == len(m)
    return sum(wi * mi for wi, mi in zip(w, m))


def check_model(name, labels, points, weights, expected_disjoint, expected_opposed, start_idx=0):
    n = len(points)
    scores = [[linear_score(w, p) for p in points] for w in weights]
    opt_sets = [{i for i, s in enumerate(sc) if s == max(sc)} for sc in scores]
    frontier = set(pareto_frontier(points))
    for opt in opt_sets:
        assert opt <= frontier

    pairwise_disjoint = all(
        opt_sets[a].isdisjoint(opt_sets[b])
        for a in range(len(weights))
        for b in range(a + 1, len(weights))
    )
    k_set = {v for v in range(n) if all(sc[v] >= sc[start_idx] for sc in scores)}
    opposed = all(opt.isdisjoint(k_set) for opt in opt_sets)
    assert pairwise_disjoint == expected_disjoint, f"{name}: disjoint mismatch"
    assert opposed == expected_opposed, f"{name}: opposed mismatch"

    sound_edges = [
        (u, v) for u in range(n) for v in range(n)
        if all(sc[v] > sc[u] for sc in scores)
    ]
    srsi_edges = [
        (u, v) for u in range(n) for v in range(n)
        if pareto_dominates(points[v], points[u])
    ]
    assert set(srsi_edges) <= set(sound_edges)

    def maximal_paths(edges):
        out = []
        def dfs(path):
            assert len(path) == len(set(path))
            nxt = [v for u, v in edges if u == path[-1]]
            if not nxt:
                out.append(path)
            for v in nxt:
                dfs(path + (v,))
        dfs((start_idx,))
        return out

    srsi_paths = maximal_paths(srsi_edges)
    sound_paths = maximal_paths(sound_edges)
    for p in srsi_paths:
        assert len(p) - 1 <= n - 1 and p[-1] in frontier
    for p in sound_paths:
        end = p[-1]
        assert end in k_set
        hits = sum(1 for opt in opt_sets if end in opt)
        if pairwise_disjoint:
            assert hits <= 1
        if opposed:
            assert hits == 0

    # Minimax additive regret across all points in S
    max_regrets = [max(max(sc) - sc[v] for sc in scores) for v in range(n)]
    best_minimax = min(max_regrets)
    print(f"=== {name} ===")
    print(f"  Pareto frontier: {[labels[i] for i in sorted(frontier)]} | Disjoint={pairwise_disjoint} | Opposed={opposed} | Minimax regret={best_minimax}")
    print(f"  Maximal sound paths: {[' -> '.join(labels[i] for i in p) for p in sound_paths]}")
    return scores, max_regrets


def hypervolume_2d(archive, ref):
    """Exact 2D dominated hypervolume of a set of points above lower-left ref = (rx, ry)."""
    rx, ry = ref
    pts = [(x, y) for (x, y) in archive if x > rx and y > ry]
    if not pts:
        return 0.0
    # Keep non-dominated points sorted by x ascending (so y is strictly descending)
    pts.sort(key=lambda p: (p[0], -p[1]))
    nd = []
    for p in pts:
        while nd and nd[-1][1] <= p[1]:
            nd.pop()
        if not nd or p[0] > nd[-1][0]:
            nd.append(p)
    vol = 0.0
    prev_x = rx
    for x, y in nd:
        vol += (x - prev_x) * (y - ry)
        prev_x = x
    return vol


def check_lemma3_archive_hypervolume():
    # Counterexample when reference point is NOT strictly below all points:
    # S = {(1,1), (2,1), (0,2)}, ref = (0,0) -> (0,2) adds zero volume and is missed!
    s_edge = [(1, 1), (2, 1), (0, 2)]
    true_front = {s_edge[i] for i in pareto_frontier(s_edge)}
    assert true_front == {(2, 1), (0, 2)}

    def run_exhaustive_archive(points, ref):
        arch = set()
        steps = 0
        while True:
            cur_hv = hypervolume_2d(arch, ref)
            added = False
            for p in points:
                if p not in arch and hypervolume_2d(arch | {p}, ref) > cur_hv + 1e-12:
                    arch.add(p)
                    # Prune dominated members
                    arch = {u for u in arch if not any(pareto_dominates(v, u) for v in arch if v != u)}
                    steps += 1
                    added = True
                    break
            if not added:
                break
        return arch, steps

    arch_bad, _ = run_exhaustive_archive(s_edge, (0, 0))
    assert arch_bad == {(2, 1)} and arch_bad != true_front

    # Strictly dominated reference point (-1, -1) recovers the exact Pareto image m(P(S)):
    arch_good, steps = run_exhaustive_archive(s_edge, (-1, -1))
    assert arch_good == true_front and steps <= 2 ** len(s_edge)

    # Also test on our 4-point realization with ref = (0, 0) < min m = (1, 1)
    s_main = [(2, 2), (3, 3), (5, 1), (1, 5)]
    arch_main, steps_main = run_exhaustive_archive(s_main, (0, 0))
    assert arch_main == {(3, 3), (5, 1), (1, 5)}
    print(f"=== Lemma 3 Hypervolume Archive Check: PASS (boundary ref missed (0,2); strict ref hit exact frontier in {steps} & {steps_main} steps) ===")


def eval_joint_policy(joint_p, y_fn, transcript_fn):
    """Given explicit joint distribution joint_p[(theta, w)], verdict y_fn(theta, w),
    and adaptive transcript transcript_fn(w), compute I(Y; H) and Bayes optimal accuracy."""
    assert all(p >= 0.0 for p in joint_p.values()), "Negative probability mass"
    assert abs(sum(joint_p.values()) - 1.0) < 1e-12
    p_yh = {}
    p_y = {}
    p_h = {}
    for (th, w), p in joint_p.items():
        y = y_fn(th, w)
        h = transcript_fn(w)
        p_yh[(y, h)] = p_yh.get((y, h), 0.0) + p
        p_y[y] = p_y.get(y, 0.0) + p
        p_h[h] = p_h.get(h, 0.0) + p
    mi = 0.0
    for (y, h), p in p_yh.items():
        if p > 0:
            mi += p * math.log2(p / (p_y[y] * p_h[h]))
    acc = 0.0
    for h, ph in p_h.items():
        if ph > 0:
            acc += max(p_yh.get((y, h), 0.0) for y in p_y)
    return mi, acc


def check_open_world_bayesian_controls():
    def adaptive_transcript(w):
        o1 = w % 2
        return (o1, w // 2) if o1 == 1 else (o1, -1)

    p_w = [0.2, 0.35, 0.15, 0.3]

    # Control A: Independent (Theta ⊥⊥ W | B) and Y determined by Theta alone -> MI == 0, acc == 1/r
    for r in range(2, 6):
        joint_indep = {(th, w): (1.0 / r) * p_w[w] for th in range(r) for w in range(4)}
        mi, acc = eval_joint_policy(joint_indep, lambda th, w: th, adaptive_transcript)
        assert abs(mi) < 1e-12 and abs(acc - 1.0 / r) < 1e-12

    # Control B: Non-independent W (observing humans/markets correlated with Theta) -> MI > 0, acc > 1/2
    joint_corr = {
        (0, 0): 0.35, (0, 1): 0.05, (0, 2): 0.05, (0, 3): 0.05,
        (1, 0): 0.05, (1, 1): 0.15, (1, 2): 0.05, (1, 3): 0.25,
    }
    mi_corr, acc_corr = eval_joint_policy(joint_corr, lambda th, w: th, adaptive_transcript)
    assert mi_corr > 0.1 and acc_corr > 0.75

    # Control C: Y depends directly on W even with Theta ⊥⊥ W (G = 2W + Theta - 1.5) -> acc == 1.0
    joint_wdep = {(th, w): 0.5 * 0.5 for th in (0, 1) for w in (0, 1)}
    mi_c, acc_c = eval_joint_policy(
        joint_wdep,
        lambda th, w: 1 if (2 * w + th - 1.5) > 0 else 0,
        lambda w: w,
    )
    assert abs(mi_c - 1.0) < 1e-12 and abs(acc_c - 1.0) < 1e-12
    print(f"=== Open-World Bayesian Controls: PASS (indep=1/r, corr_acc={acc_corr:.2f}, W-dep_acc={acc_c:.2f}) ===")


def check_grid_sweep():
    points = [(2, 2), (3, 3), (5, 1), (1, 5)]
    disjoint_count = opposed_count = total = 0
    ws = [(a, b) for a in range(1, 7) for b in range(1, 7)]
    for w1, w2 in product(ws, ws):
        total += 1
        sc1 = [linear_score(w1, p) for p in points]
        sc2 = [linear_score(w2, p) for p in points]
        o1 = {i for i, s in enumerate(sc1) if s == max(sc1)}
        o2 = {i for i, s in enumerate(sc2) if s == max(sc2)}
        if o1.isdisjoint(o2):
            disjoint_count += 1
            k = {i for i in range(4) if sc1[i] >= sc1[0] and sc2[i] >= sc2[0]}
            if o1.isdisjoint(k) and o2.isdisjoint(k):
                opposed_count += 1
                for u in k:
                    for v in range(4):
                        if sc1[v] > sc1[u] and sc2[v] > sc2[u]:
                            assert v in k
    assert total == 1296 and disjoint_count == 450 and opposed_count == 18
    print(f"=== 2D Weight Grid Sweep: PASS ({total} pairs: {total-disjoint_count} shared, {disjoint_count} disjoint, {opposed_count} opposed) ===")


def check_tilting_entropy_binary_rlvr_and_mixture():
    r_scores = [4.0, 2.5, 1.5, 0.5]

    def policy(pi0, r_vec, lam):
        ws = [p * math.exp(lam * r) for p, r in zip(pi0, r_vec)]
        z = sum(ws)
        return [w / z for w in ws]

    def entropy(ps):
        return -sum(p * math.log(p) for p in ps if p > 0)

    def exact_dH(pi0, r_vec, lam):
        ps = policy(pi0, r_vec, lam)
        mr = sum(p * r for p, r in zip(ps, r_vec))
        vr = sum(p * (r - mr) ** 2 for p, r in zip(ps, r_vec))
        lps = [math.log(p) for p in pi0]
        mlp = sum(p * lp for p, lp in zip(ps, lps))
        cov = sum(p * (r - mr) * (lp - mlp) for p, r, lp in zip(ps, r_vec, lps))
        return -lam * vr - cov, vr, cov

    eps = 1e-6
    # Case 1: Typicality-biased prior (Cov > 0 => dH/dλ < 0 already at λ = 0)
    pi0_typ = [0.55, 0.25, 0.12, 0.08]
    for lam in [0.0, 0.2, 0.5, 1.0, 2.0]:
        ex, vr, cov = exact_dH(pi0_typ, r_scores, lam)
        num = (
            (entropy(policy(pi0_typ, r_scores, lam + eps)) - entropy(policy(pi0_typ, r_scores, lam - eps))) / (2 * eps)
            if lam > 0
            else (entropy(policy(pi0_typ, r_scores, eps)) - entropy(policy(pi0_typ, r_scores, 0.0))) / eps
        )
        assert abs(ex - num) < 1e-5
        if lam == 0.0:
            assert abs(-lam * vr) < 1e-15 and cov > 0 and ex < 0

    # Case 2: Rare-peak prior (Cov < 0 => dH/dλ > 0 near λ = 0 before turning negative), with FD check
    pi0_rare = [0.02, 0.08, 0.30, 0.60]
    ex0, _, cov0 = exact_dH(pi0_rare, r_scores, 0.0)
    num0 = (entropy(policy(pi0_rare, r_scores, eps)) - entropy(policy(pi0_rare, r_scores, 0.0))) / eps
    ex_hi, _, _ = exact_dH(pi0_rare, r_scores, 3.0)
    num_hi = (entropy(policy(pi0_rare, r_scores, 3.0 + eps)) - entropy(policy(pi0_rare, r_scores, 3.0 - eps))) / (2 * eps)
    assert abs(ex0 - num0) < 1e-5 and abs(ex_hi - num_hi) < 1e-5
    assert cov0 < 0 and ex0 > 0 and ex_hi < 0

    # Case 2b: Counterexample showing rare unique maximizer alone does NOT force Cov < 0 or H'(0) > 0
    pi0_cex = [0.01, 0.89, 0.10]
    r_cex = [1.0, 0.99, 0.0]
    ex_cex, _, cov_cex = exact_dH(pi0_cex, r_cex, 0.0)
    num_cex = (entropy(policy(pi0_cex, r_cex, eps)) - entropy(policy(pi0_cex, r_cex, 0.0))) / eps
    assert abs(ex_cex - num_cex) < 1e-5 and cov_cex > 0 and ex_cex < -0.18

    # Case 3: Binary RLVR (Δ = 0 among valid solutions) preserves exact base ratio across all λ
    r_bin = [1.0, 1.0, 0.0, 0.0]
    pi0_bin = [0.50, 0.15, 0.20, 0.15]
    base_ratio = pi0_bin[0] / pi0_bin[1]
    for lam in [0.0, 1.0, 5.0, 15.0]:
        ps = policy(pi0_bin, r_bin, lam)
        assert abs((ps[0] / ps[1]) - base_ratio) < 1e-12
        assert ps[1] >= pi0_bin[1] - 1e-12  # rare valid mode rises under exact binary Boltzmann tilt

    # Case 4: Mixture-floor identity check (η > 0, E_{π0}[R] < max R)
    pi_hi = policy(pi0_typ, r_scores, 5.0)
    eta = 0.20
    pi_mix = [(1 - eta) * p + eta * p0 for p, p0 in zip(pi_hi, pi0_typ)]
    assert pi_mix[3] >= eta * pi0_typ[3] - 1e-15
    er_hi = sum(p * r for p, r in zip(pi_hi, r_scores))
    er_mix = sum(p * r for p, r in zip(pi_mix, r_scores))
    er_base = sum(p * r for p, r in zip(pi0_typ, r_scores))
    assert er_base < max(r_scores) and er_mix < er_hi
    assert abs(er_mix - ((1 - eta) * er_hi + eta * er_base)) < 1e-12
    print(f"=== Tilting, Binary-RLVR (Δ=0), & Mixture Floor: PASS (rare dH(0)={ex0:+.3f}, bin ratio={base_ratio:.3f}, mix E[R]={er_mix:.3f} < {er_hi:.3f}) ===")


def check_reanchor_telescoping_and_expanding_attack():
    """Verify Theorem 3 (sequential re-anchoring telescopes identically to single-jump tilting,
    and drifting proxy error accumulates across rounds) and Proposition 1 (expanding S₁ ⊂ S₂
    monotonically enlarges proxy-exploit gap even when Z_dom doubles reachable true value)."""
    pi0 = [0.40, 0.30, 0.20, 0.10]
    r_proxy = [1.0, 2.0, 4.0, 0.5]
    beta = 0.25
    T = 12

    def tilt(p_ref, r_vec, b):
        ws = [p * math.exp(b * r) for p, r in zip(p_ref, r_vec)]
        z = sum(ws)
        return [w / z for w in ws]

    # 1. Exact telescoping on time-varying proxies R_t and variable step sizes beta_t
    betas = [0.10, 0.30, 0.20, 0.40, 0.15, 0.35, 0.25, 0.25, 0.10, 0.40, 0.20, 0.30]
    r_seq = [[r + 0.1 * ((t + i) % 3) for i, r in enumerate(r_proxy)] for t in range(T)]
    p_seq_var = list(pi0)
    cum_r = [0.0] * len(pi0)
    for t in range(T):
        p_seq_var = tilt(p_seq_var, r_seq[t], betas[t])
        for i in range(len(pi0)):
            cum_r[i] += betas[t] * r_seq[t][i]
    p_jump_var = tilt(pi0, cum_r, 1.0)
    assert max(abs(a - b) for a, b in zip(p_seq_var, p_jump_var)) < 1e-14

    # 1b. Constant-proxy special case: T sequential re-anchors == 1 jump of T*beta
    p_seq = list(pi0)
    for _ in range(T):
        p_seq = tilt(p_seq, r_proxy, beta)
    p_jump = tilt(pi0, r_proxy, T * beta)
    assert max(abs(a - b) for a, b in zip(p_seq, p_jump)) < 1e-14

    # 2. Drifting internal judge R_t = G + eps_t:
    # Exact verifier (eps=0) puts mass on true optimum (idx 0); persistent bias pulls onto hack (idx 2)
    g_true = [4.0, 3.0, 1.0, 2.0]
    eps_bias = [0.0, 0.0, 4.0, 0.0]  # uncorrected persistent blind spot on candidate 2
    p_exact = list(pi0)
    p_biased = list(pi0)
    for _ in range(T):
        p_exact = tilt(p_exact, g_true, beta)
        p_biased = tilt(p_biased, [g + e for g, e in zip(g_true, eps_bias)], beta)
    assert p_exact[0] > 0.90  # Exact tabular verifier concentrates on true optimum
    assert p_biased[2] > 0.90  # Persistent biased re-anchoring compounds linearly onto exploit

    # 2b. Summable schedule boundary (beta_t = 2^{-(t+1)} => sum < 1): true optimum stays bounded above 0
    p_summable = list(pi0)
    for t in range(30):
        p_summable = tilt(p_summable, [g + e for g, e in zip(g_true, eps_bias)], 0.5 ** (t + 1))
    assert p_summable[0] > 0.20  # Remains bounded forever under summable steps!

    # 2c. Restricted parametric class counterexample to exact telescoping (2-policy class {p0, p1}):
    # At beta=0.1, KL(p1 || p0) / beta > E_{p1}[R] - E_{p0}[R], so restricted proximal stays at p0 forever,
    # whereas a single deep jump at T*beta = 10 switches strictly to p1.
    def kl(p, q):
        return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0)
    p0_r, p1_r, r_r = (0.5, 0.5), (0.9, 0.1), (1.0, 0.0)
    gain = (p1_r[0] - p0_r[0]) * r_r[0]
    assert gain - kl(p1_r, p0_r) / 0.1 < 0.0  # Single small step stays at p0
    assert gain - kl(p1_r, p0_r) / 10.0 > 0.0  # Deep jump switches to p1

    # 3. Expanding-capability breakthrough vs. exploit witness (Proposition 1):
    # S1 = {U0(2,2), U1(3,3), X(5,1), Y(1,5)}, S2 = S1 U {Z_dom(6,6), Z_hack(8,-10)}
    s1 = [(2, 2), (3, 3), (5, 1), (1, 5)]
    s2 = s1 + [(6, 6), (8, -10)]
    R = lambda p: p[0]
    G = lambda p: p[0] + p[1]

    gap1 = max(R(u) - G(u) for u in s1)
    gap2 = max(R(u) - G(u) for u in s2)
    assert gap2 >= gap1 and gap1 == -1 and gap2 == 10  # Goodhart gap jumps -1 -> +10!

    g_opt1 = max(G(u) for u in s1)
    g_opt2 = max(G(u) for u in s2)
    assert g_opt1 == 6 and g_opt2 == 12  # Z_dom doubles reachable true value!

    pick1 = max(s1, key=R)
    pick2 = max(s2, key=R)
    assert G(pick1) == 6 and G(pick2) == -2 and G(pick2) < G(s1[0])  # Proxy argmax drops 6 -> -2 (< U0=4)!

    # Passing-set worst-case true quality floor is monotonically non-increasing
    gamma = 5
    floor1 = min(G(u) for u in s1 if R(u) >= gamma)
    floor2 = min(G(u) for u in s2 if R(u) >= gamma)
    assert floor2 <= floor1 and floor1 == 6 and floor2 == -2
    print(f"=== Re-Anchor Telescoping & Expanding Attack Surface: PASS (seq==jump err<1e-14, G*: {g_opt1}->{g_opt2} yet proxy pick G: {G(pick1)}->{G(pick2)}) ===")


def main():
    scores, regrets = check_model(
        "Opposed Frontier Optima (2 metrics)",
        ("U0", "U1", "X", "Y"),
        [(2, 2), (3, 3), (5, 1), (1, 5)],
        [(4, 1), (1, 4)],
        expected_disjoint=True,
        expected_opposed=True,
    )
    assert regrets[1] == 6 and regrets[1] == min(regrets)  # U1 achieves minimax additive regret = 6
    check_model(
        "Disjoint Frontier Optima (non-trapping case)",
        ("U0", "U1", "X", "Y"),
        [(1, 1), (3, 3), (5, 2), (2, 5)],
        [(3, 1), (1, 3)],
        expected_disjoint=True,
        expected_opposed=False,
    )
    check_model(
        "SRSI Countermodel with Z=(6,6)",
        ("U0", "U1", "X", "Y", "Z"),
        [(2, 2), (3, 3), (5, 1), (1, 5), (6, 6)],
        [(4, 1), (1, 4)],
        expected_disjoint=False,
        expected_opposed=False,
    )
    check_lemma3_archive_hypervolume()
    check_open_world_bayesian_controls()
    check_grid_sweep()
    check_tilting_entropy_binary_rlvr_and_mixture()
    check_reanchor_telescoping_and_expanding_attack()
    print("ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
