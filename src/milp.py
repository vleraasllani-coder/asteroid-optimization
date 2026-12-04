"""MILP: gjen caktimin më të mirë të asteroideve për dritare të dhëna.

Çfarë bën:
    Kur dritaret janë të caktuara, gjen se cilin asteroid duhet t'i
    dërgojmë cilit stacion. E shkruan problemin si model matematik dhe ia
    jep një programi të gatshëm zgjidhjeje (HiGHS).

Si funksionon:
    1. Për çdo mbërritje të mundshme brenda dritareve, krijon një pyetje
       po/jo: "a e përdorim këtë?".
    2. Shton rregullat: çdo asteroid përdoret më së shumti një herë, dhe
       çdo stacion merr nga çdo material të paktën sa M_min.
    3. HiGHS kërkon përgjigjet që e bëjnë M_min sa më të madh.
    4. Versioni i lehtë (LP) lejon edhe copa asteroidesh. Është shumë i
       shpejtë dhe tregon kufirin që nuk mund të kalohet.

Rezultati:
    M_min = 9.227 te dritaret e dhëna nga një hibrid i mëparshëm. Te
    dritaret e Greedy-t, M_min u rrit nga 5.151 në 7.909.

Pse e përdorëm:
    Sepse cakton shumë më mirë se Greedy: me të njëjtat dritare, rezultati
    rritet nga 6% deri në 54%.

Si ekzekutohet, nga rrënja e projektit:  python src/milp.py
(esa_udp.py e kërkon databazën te ./data/spoc/scheduling/candidates.txt)
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from evaluate import (N_ASTEROIDE, N_KOHE, N_MATERIALE, N_STACIONE, build_x,
                      evaluate, is_valid, load_data)
from greedy import dritare_sipas_mundesive, greedy_assignment

RRENJA = Path(__file__).resolve().parent.parent
MAX_MUNDESI = 7  # get_bounds() i ESA-s nuk lejon opportunity_id më të madh

# Dritaret e gjetura nga një hibrid SA+MILP, {stacioni: [fillimi, fundi]}
DRITARET_HIBRID = {
    1: [0.0, 23.4483], 3: [24.4484, 30.0569], 8: [31.057, 37.5304],
    7: [38.5305, 42.4913], 11: [43.4914, 47.0601], 5: [48.0602, 51.5007],
    9: [52.5008, 55.1185], 4: [56.1186, 61.8887], 10: [62.8888, 66.6622],
    12: [67.6623, 71.2821], 6: [72.2822, 74.1182], 2: [75.1183, 80.0],
}


def milp_assignment(dritaret, relaksim=False, time_limit=60):
    """Kthen (M_min, caktimet, gap) për dritaret e dhëna.

    relaksim=False: x binare. M_min llogaritet nga caktimet e gjetura.
    relaksim=True : LP, x në [0, 1]. M_min është kufi i sipërm dhe caktimet
                    janë None, sepse x-et mund të jenë thyesore.
    Nëse s'gjendet zgjidhje brenda kohës, kthen (None, None, None).
    """
    # Një variabël për çdo mundësi që bie brenda dritares së stacionit të vet
    mundesite = [
        (a, s, o, opp[1:])
        for a, stacionet in load_data().items()
        for s, lista in stacionet.items()
        for o, opp in enumerate(lista, start=1)
        if o <= MAX_MUNDESI and dritaret[s - 1][0] <= opp[0] <= dritaret[s - 1][1]
    ]
    n = len(mundesite)  # variablat 0..n-1 janë x, variabla n është t

    # Matrica e kufizimeve: 340 rreshta për asteroidet, 36 për masat.
    # Ruhen vetëm elementet jo zero (matricë e rrallë)
    rreshtat, kolonat, vlerat = [], [], []
    for j, (a, s, _, masa) in enumerate(mundesite):
        # Asteroidi: Σ x <= 1
        rreshtat.append(a - 1)
        kolonat.append(j)
        vlerat.append(1.0)
        # Stacioni × materiali: Σ masa·x - t >= 0
        for m in range(N_MATERIALE):
            rreshtat.append(N_ASTEROIDE + (s - 1) * N_MATERIALE + m)
            kolonat.append(j)
            vlerat.append(masa[m])
    n_masat = N_STACIONE * N_MATERIALE
    for k in range(n_masat):
        rreshtat.append(N_ASTEROIDE + k)
        kolonat.append(n)
        vlerat.append(-1.0)
    A = coo_matrix((vlerat, (rreshtat, kolonat)),
                   shape=(N_ASTEROIDE + n_masat, n + 1)).tocsr()
    poshte = np.concatenate([np.full(N_ASTEROIDE, -np.inf), np.zeros(n_masat)])
    lart = np.concatenate([np.ones(N_ASTEROIDE), np.full(n_masat, np.inf)])

    # milp minimizon, prandaj maksimizimi i t bëhet minimizim i -t
    c = np.zeros(n + 1)
    c[n] = -1.0
    # 1 = numër i plotë, 0 = i vazhdueshëm (t është gjithmonë i vazhdueshëm)
    integrality = np.zeros(n + 1) if relaksim else np.append(np.ones(n), 0)
    kufijte = Bounds(np.zeros(n + 1), np.append(np.ones(n), np.inf))

    rez = milp(c, constraints=LinearConstraint(A, poshte, lart),
               integrality=integrality, bounds=kufijte,
               options={"time_limit": time_limit})
    if rez.x is None:
        return None, None, None
    if relaksim:
        return rez.x[n], None, 0.0

    # Zgjidhësi kthen p.sh. 0.9999999, prandaj pragu 0.5
    caktimet = {a: (s, o) for j, (a, s, o, _) in enumerate(mundesite)
                if rez.x[j] > 0.5}
    # M_min e vërtetë nga caktimet, jo t-ja me rrumbullakime
    return evaluate(build_x(dritaret, caktimet))[0], caktimet, rez.mip_gap


def main():
    # Importohet këtu, sepse e lexon databazën menjëherë kur importohet
    from esa_udp import udp

    load_data()  # leximi i databazës të mos hyjë në kohën e parë
    rastet = {"greedy": dritare_sipas_mundesive()}
    for emri in ("hill_climbing", "simulated_annealing", "genetic_algorithm"):
        with open(RRENJA / "solutions" / f"{emri}.json", encoding="utf-8") as f:
            x = json.load(f)["x"]
        rastet[emri] = [x[i:i + 2] for i in range(0, N_KOHE, 2)]
    rastet["hibrid_sa_milp"] = [DRITARET_HIBRID[s]
                                for s in range(1, N_STACIONE + 1)]

    print(f"{'dritaret':<20} | {'Greedy':>8} | {'MILP':>8} | {'LP (kufiri)':>11} "
          f"| {'gap':>7} | {'koha MILP':>9} | {'koha LP':>8}")
    me_e_mira = None  # (emri, x, rezultati, kufiri LP, gap)
    for emri, dritaret in rastet.items():
        m_greedy = evaluate(build_x(dritaret, greedy_assignment(dritaret)))[0]
        fillimi = time.perf_counter()
        m_milp, caktimet, gap = milp_assignment(dritaret)
        koha_milp = time.perf_counter() - fillimi
        fillimi = time.perf_counter()
        m_lp, _, _ = milp_assignment(dritaret, relaksim=True)
        koha_lp = time.perf_counter() - fillimi
        if m_milp is None or m_lp is None:
            print(f"{emri:<20} | {m_greedy:8.3f} | pa zgjidhje brenda kohës")
            continue
        print(f"{emri:<20} | {m_greedy:8.3f} | {m_milp:8.3f} | {m_lp:11.3f} "
              f"| {gap:7.3%} | {koha_milp:7.1f} s | {koha_lp:6.2f} s", flush=True)

        x = build_x(dritaret, caktimet)
        rez = evaluate(x)
        if is_valid(rez) and (me_e_mira is None or rez[0] > me_e_mira[2][0]):
            me_e_mira = (emri, x, rez, m_lp, gap)

    if me_e_mira is None:
        return
    emri, x, rez, m_lp, gap = me_e_mira
    rruga = RRENJA / "solutions" / "milp.json"
    with open(rruga, "w", encoding="utf-8") as f:
        json.dump({"metoda": "milp", "dritaret": emri, "M_min": rez[0],
                   "kufiri_lp": m_lp, "gap": gap, "rezultati": rez, "x": x}, f)

    # E lexojmë përsëri nga skedari dhe e kontrollojmë te ne dhe te ESA
    with open(rruga, encoding="utf-8") as f:
        x_lexuar = json.load(f)["x"]
    yni, esa = evaluate(x_lexuar), udp.fitness(x_lexuar)
    lb, ub = udp.get_bounds()
    brenda = all(p <= v <= l for p, v, l in zip(lb, x_lexuar, ub))
    assert yni == rez and is_valid(yni)
    assert is_valid(esa) and brenda and abs(yni[0] + esa[0]) <= 1e-4
    print(f"\nMë e mira: {emri}, {yni}")
    print(f"ESA: M_min = {-esa[0]:.6f}, e vlefshme: {is_valid(esa)}, "
          f"brenda kufijve: {brenda}")


if __name__ == "__main__":
    main()
