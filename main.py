import math
import time

import numpy as np
from numba import njit

TAPS = [
    (1 << 3) | (1 << 0),  # p1: x^10+x^3+1
    (1 << 7) | (1 << 0),  # p2: x^10+x^7+1
    (1 << 4) | (1 << 3) | (1 << 1) | (1 << 0),  # p3: x^10+x^4+x^3+x+1
    (1 << 8) | (1 << 3) | (1 << 2) | (1 << 0),  # p4: x^10+x^8+x^3+x^2+1
    (1 << 8) | (1 << 4) | (1 << 3) | (1 << 0),  # p5: x^10+x^8+x^4+x^3+1
    (1 << 8) | (1 << 5) | (1 << 1) | (1 << 0),  # p6: x^10+x^8+x^5+x+1
]


def build_truth_table():
    tt = np.zeros(64, dtype=np.int8)
    for x in range(64):
        x0, x1, x2, x3, x4, x5 = [(x >> i) & 1 for i in range(6)]
        tt[x] = (
            x0 * x2 * x5
            ^ x1 * x2 * x5
            ^ x1 * x5
            ^ x2 * x3 * x5
            ^ x2 * x4 * x5
            ^ x2 * x5
            ^ x2
            ^ x3 * x5
        )
    return tt


def fwht(tt):
    f = 1 - 2 * tt.astype(np.float64)
    h = 1
    while h < len(f):
        for i in range(0, len(f), h * 2):
            for j in range(i, i + h):
                f[j], f[j + h] = f[j] + f[j + h], f[j] - f[j + h]
        h *= 2
    return f


def hw(n):
    return bin(n).count("1")


def compute_T(epsilon, k, m=10, delta=0.01):
    return math.ceil(8 * epsilon ** (-2) * math.log(2 ** (m * k) / delta))


def analyze(tt):
    wht = fwht(tt.copy())
    n = 64

    print("=" * 60)
    print("КРОК 1. АНАЛІЗ КОМБІНУВАЛЬНОЇ ФУНКЦІЇ f")
    print("=" * 60)
    print(f"\nf(x) = x0x2x5 + x1x2x5 + x1x5 + x2x3x5 + x2x4x5 + x2x5 + x2 + x3x5")
    print(
        f"\nf_hat(0) = {int(wht[0])}  ({'збалансована' if wht[0] == 0 else 'незбалансована'})"
    )

    print("\nУсі афінні аналоги (f_hat != 0), відсортовані за |f_hat|:")
    print(
        f"{'alpha':8s} {'вага':5s} {'регістри':12s} {'f_hat':7s}  {'eps':6s}  {'p':6s}  {'аналог'}"
    )
    print("-" * 72)
    items = [(abs(wht[a]), a, wht[a]) for a in range(1, 64) if abs(wht[a]) > 1e-9]
    items.sort(reverse=True)
    for _, alpha, fh in items:
        w = hw(alpha)
        regs = [i + 1 for i in range(6) if (alpha >> i) & 1]
        eps = abs(fh) / n
        p = 0.5 * (1 + eps)
        c = 1 if fh < 0 else 0
        terms = " ⊕ ".join(f"x{i}" for i in range(6) if (alpha >> i) & 1)
        approx_str = f"{terms} ⊕ 1" if c else terms
        regs_str = str(regs)
        print(
            f"{alpha:06b}   {w:3d}   R{regs_str:<14}  {fh:+6.0f}   {eps:.4f}  {p:.4f}  f ≈ {approx_str}"
        )

    # Correlation immunity
    cor = 0
    for k in range(1, 7):
        if all(abs(wht[a]) < 1e-9 for a in range(1, 64) if hw(a) <= k):
            cor = k
        else:
            break
    print(f"\nКореляційна імунність: cor(f) = {cor}")

    return wht, items


# ── numba kernels ──────────────────────────────────────────────────────────────


@njit
def _parity(x):
    x = x & 0x3FF
    x ^= x >> 5
    x ^= x >> 2
    x ^= x >> 1
    x ^= x >> 4  # cover bit 4
    x ^= x >> 3  # and bit 3
    # fast parity via bit tricks (10-bit value)
    return x & 1


@njit
def _parity10(x):
    # correct popcount parity for 10-bit x
    c = 0
    while x:
        c ^= x & 1
        x >>= 1
    return c


@njit
def _lfsr_step(state, taps):
    out = state & 1
    fb = _parity10(state & taps)
    return ((state >> 1) | (fb << 9)) & 0x3FF, out


@njit
def attack_single(gamma, taps, T, c_val):
    """Brute-force single LFSR initial state."""
    best_dist = T + 1
    best_state = 0
    for s in range(1024):
        state = s
        dist = 0
        for t in range(T):
            out = state & 1
            fb = _parity10(state & taps)
            state = ((state >> 1) | (fb << 9)) & 0x3FF
            if out != (gamma[t] ^ c_val):
                dist += 1
                if dist >= best_dist:
                    break
        if dist < best_dist:
            best_dist = dist
            best_state = s
    return best_state, best_dist


@njit
def attack_pair(gamma, taps_i, taps_j, T, c_val):
    """Brute-force pair of LFSR initial states."""
    best_dist = T + 1
    best_si = 0
    best_sj = 0
    for si in range(1024):
        for sj in range(1024):
            si_st = si
            sj_st = sj
            dist = 0
            for t in range(T):
                bi = si_st & 1
                fb_i = _parity10(si_st & taps_i)
                si_st = ((si_st >> 1) | (fb_i << 9)) & 0x3FF
                bj = sj_st & 1
                fb_j = _parity10(sj_st & taps_j)
                sj_st = ((sj_st >> 1) | (fb_j << 9)) & 0x3FF
                if (bi ^ bj) != (gamma[t] ^ c_val):
                    dist += 1
                    if dist >= best_dist:
                        break
            if dist < best_dist:
                best_dist = dist
                best_si = si
                best_sj = sj
    return best_si, best_sj, best_dist


@njit
def attack_last(gamma, known_states, known_taps, unknown_taps, T):
    """Exact attack on 1 unknown LFSR given 5 known states."""
    best_matches = -1
    best_state = 0
    for su in range(1024):
        k_st = known_states.copy()
        u_st = su
        matches = 0
        for t in range(T):
            bits = np.zeros(6, dtype=np.uint8)
            for i in range(5):
                bits[i] = k_st[i] & 1
                fb = _parity10(k_st[i] & known_taps[i])
                k_st[i] = ((k_st[i] >> 1) | (fb << 9)) & 0x3FF
            bits[5] = u_st & 1
            fb_u = _parity10(u_st & unknown_taps)
            u_st = ((u_st >> 1) | (fb_u << 9)) & 0x3FF
            x0, x1, x2, x3, x4, x5 = (
                bits[0],
                bits[1],
                bits[2],
                bits[3],
                bits[4],
                bits[5],
            )
            f_val = (
                x0 * x2 * x5
                ^ x1 * x2 * x5
                ^ x1 * x5
                ^ x2 * x3 * x5
                ^ x2 * x4 * x5
                ^ x2 * x5
                ^ x2
                ^ x3 * x5
            )
            if f_val == gamma[t]:
                matches += 1
        if matches > best_matches:
            best_matches = matches
            best_state = su
    return best_state, best_matches


@njit
def gen_keystream(states, taps_arr, length):
    st = states.copy()
    ks = np.zeros(length, dtype=np.uint8)
    for t in range(length):
        bits = np.zeros(6, dtype=np.uint8)
        for i in range(6):
            bits[i] = st[i] & 1
            fb = _parity10(st[i] & taps_arr[i])
            st[i] = ((st[i] >> 1) | (fb << 9)) & 0x3FF
        x0, x1, x2, x3, x4, x5 = bits[0], bits[1], bits[2], bits[3], bits[4], bits[5]
        ks[t] = (
            x0 * x2 * x5
            ^ x1 * x2 * x5
            ^ x1 * x5
            ^ x2 * x3 * x5
            ^ x2 * x4 * x5
            ^ x2 * x5
            ^ x2
            ^ x3 * x5
        )
    return ks


def main():
    # ── Read gamma ────────────────────────────────────────────────────────────
    with open("Gamma/V7.txt") as fh:
        raw = fh.read().strip()
    gamma = np.array([int(c) for c in raw if c in "01"], dtype=np.uint8)
    N = len(gamma)
    print(f"Зчитано гаму: {N} бітів\n")

    # ── Warm-up numba ─────────────────────────────────────────────────────────
    print("Компіляція numba JIT (перший запуск)...")
    _dummy = np.zeros(10, dtype=np.uint8)
    attack_single(_dummy, 9, 10, np.uint8(0))
    attack_pair(_dummy, 9, 9, 10, np.uint8(0))
    print("Готово.\n")

    # ── Step 1: Analyze f ─────────────────────────────────────────────────────
    tt = build_truth_table()
    wht, sorted_items = analyze(tt)

    # ── Step 2: Choose approximations ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("КРОК 2. ВИБІР АНАЛОГІВ ТА ПАРАМЕТРІВ АТАКИ")
    print("=" * 60)

    # Best weight-1: alpha = e_2 (R3), f_hat=+32, eps=0.5, c=0
    # Best weight-2 covering R1+R5: alpha=0b010001, f_hat=+16, c=0
    # Best weight-2 covering R2+R4: alpha=0b001010, f_hat=+16, c=0
    # R6 last: exact brute force with known R1-R5

    chosen = [
        (0b000100, 0.5, 0, "f ≈ x2", "R3", 1, [2]),
        (0b010001, 0.25, 0, "f ≈ x0⊕x4", "R1,R5", 2, [0, 4]),
        (0b001010, 0.25, 0, "f ≈ x1⊕x3", "R2,R4", 2, [1, 3]),
    ]

    print(f"\n{'#':3s} {'аналог':15s} {'реєстри':10s} {'eps':8s} {'T':8s}")
    print("-" * 50)
    Ts = []
    for idx, (alpha, eps, c, desc, regs_str, k, _) in enumerate(chosen):
        T = compute_T(eps, k)
        Ts.append(T)
        print(f"g{idx + 1}: {desc:15s} {regs_str:10s} {eps:.4f}  {T}")
    print(f"g4: точний перебір   R6         —       50000 (верифікація)")
    print(f"\nПараметри: delta=0.01, m=10")

    # ── Step 3: Attack ────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("КРОК 3. ВІДНОВЛЕННЯ ПОЧАТКОВИХ СТАНІВ")
    print("=" * 60)

    taps_arr = np.array(TAPS, dtype=np.int32)
    found_states = [None] * 6  # states for R1..R6 (index 0..5)

    # ── Attack 1: R3 (x2) single ──────────────────────────────────────────────
    T1 = Ts[0]
    g1_alpha, g1_eps, g1_c, g1_desc, g1_regs, _, g1_ridx = chosen[0]
    print(f"\nАтака 1: {g1_desc}  |  реєстр R3  |  T={T1}")
    t0 = time.time()
    s3, dist1 = attack_single(gamma[:T1], TAPS[2], T1, np.uint8(g1_c))
    dt1 = time.time() - t0
    found_states[2] = s3
    print(f"  Знайдений стан R3 = {s3} ({s3:010b})")
    print(f"  Відстань Гемінга: {dist1}/{T1}  ({dist1 / T1:.4f})")
    expected_min = T1 * (0.5 - g1_eps / 2)
    print(
        f"  Очікувана мінімальна відстань ≈ {expected_min:.1f} ({expected_min / T1:.4f})"
    )
    print(f"  Час: {dt1:.3f} с")

    # ── Attack 2: (R1, R5) pair ───────────────────────────────────────────────
    T2 = Ts[1]
    g2_alpha, g2_eps, g2_c, g2_desc, g2_regs, _, g2_ridx = chosen[1]
    print(f"\nАтака 2: {g2_desc}  |  реєстри R1,R5  |  T={T2}")
    t0 = time.time()
    s1, s5, dist2 = attack_pair(gamma[:T2], TAPS[0], TAPS[4], T2, np.uint8(g2_c))
    dt2 = time.time() - t0
    found_states[0] = s1
    found_states[4] = s5
    print(f"  Знайдений стан R1 = {s1} ({s1:010b})")
    print(f"  Знайдений стан R5 = {s5} ({s5:010b})")
    print(f"  Відстань Гемінга: {dist2}/{T2}  ({dist2 / T2:.4f})")
    expected_min2 = T2 * (0.5 - g2_eps / 2)
    print(
        f"  Очікувана мінімальна відстань ≈ {expected_min2:.1f} ({expected_min2 / T2:.4f})"
    )
    print(f"  Час: {dt2:.3f} с")

    # ── Attack 3: (R2, R4) pair ───────────────────────────────────────────────
    T3 = Ts[2]
    g3_alpha, g3_eps, g3_c, g3_desc, g3_regs, _, g3_ridx = chosen[2]
    print(f"\nАтака 3: {g3_desc}  |  реєстри R2,R4  |  T={T3}")
    t0 = time.time()
    s2, s4, dist3 = attack_pair(gamma[:T3], TAPS[1], TAPS[3], T3, np.uint8(g3_c))
    dt3 = time.time() - t0
    found_states[1] = s2
    found_states[3] = s4
    print(f"  Знайдений стан R2 = {s2} ({s2:010b})")
    print(f"  Знайдений стан R4 = {s4} ({s4:010b})")
    print(f"  Відстань Гемінга: {dist3}/{T3}  ({dist3 / T3:.4f})")
    expected_min3 = T3 * (0.5 - g3_eps / 2)
    print(
        f"  Очікувана мінімальна відстань ≈ {expected_min3:.1f} ({expected_min3 / T3:.4f})"
    )
    print(f"  Час: {dt3:.3f} с")

    # ── Attack 4: R6 exact ────────────────────────────────────────────────────
    print(f"\nАтака 4: точний перебір R6  |  T={N}")
    known_states_np = np.array([found_states[i] for i in range(5)], dtype=np.int32)
    known_taps_np = np.array([TAPS[i] for i in range(5)], dtype=np.int32)
    t0 = time.time()
    s6, matches4 = attack_last(gamma, known_states_np, known_taps_np, TAPS[5], N)
    dt4 = time.time() - t0
    found_states[5] = s6
    print(f"  Знайдений стан R6 = {s6} ({s6:010b})")
    print(f"  Збігів: {matches4}/{N}  ({matches4 / N:.6f})")
    print(f"  Час: {dt4:.3f} с")

    # ── Step 4: Verification ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("КРОК 4. ВЕРИФІКАЦІЯ")
    print("=" * 60)
    states_np = np.array(found_states, dtype=np.int32)
    keystream = gen_keystream(states_np, taps_arr, N)
    mismatches = int(np.sum(keystream != gamma))
    print(f"\nЗгенерована гама vs V7.txt: {N - mismatches}/{N} збігів")
    if mismatches == 0:
        print("ВЕРИФІКАЦІЯ ПРОЙДЕНА — повний збіг з відрізком гами!")
    else:
        print(f"ПОМИЛКА: {mismatches} розбіжностей")

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТИ")
    print("=" * 60)
    print("\nПочаткові стани регістрів:")
    for i, s in enumerate(found_states):
        print(f"  R{i + 1}: {s:5d}  (бітовий рядок: {s:010b})")
    print(f"\nЗагальний час (без JIT-компіляції): {dt1 + dt2 + dt3 + dt4:.2f} с")


if __name__ == "__main__":
    main()
