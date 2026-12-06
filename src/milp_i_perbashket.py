"""MILP i përbashkët: zgjedh njëkohësisht kufijtë e dritareve dhe asteroidet.

Çfarë bën:
    Te metodat e tjera, dritaret zgjidhen veçmas dhe asteroidet caktohen
    pas tyre. Këtu, për një rend të fiksuar stacionesh, një model i vetëm
    MILP zgjedh bashkë edhe ku vendoset çdo kufi mes dy dritareve, edhe
    cilët asteroide dërgohen te cili stacion.

Si funksionon:
    1. Nis nga zgjidhja ILS (solutions/ils.json): merr rendin e stacioneve
       dhe 11 kufijtë mes dritareve. Kufiri është mesi i pushimit mes dy
       dritareve fqinje.
    2. Çdo kufi mund të lëvizë deri në 0.5 ditë majtas ose djathtas.
    3. Për çdo vend θ ku mund të bjerë kufiri k, krijon një pyetje po/jo:
       z[k, θ] = 1 do të thotë "kufiri k është në θ ose më djathtas".
       Nëse kufiri është djathtas θ2, është edhe djathtas çdo θ1 < θ2,
       prandaj z[k, θ1] >= z[k, θ2].
    4. Një mbërritje t e stacionit majtas kufirit lejohet vetëm nëse
       kufiri >= t + h/2. Një mbërritje e stacionit djathtas lejohet vetëm
       nëse kufiri <= t - h/2. Këtu h = 1.0001 është pushimi mes dritareve.
    5. Rregullat e zakonshme: çdo asteroid përdoret më së shumti një herë,
       dhe çdo stacion merr nga çdo material të paktën M_min.
    6. HiGHS maksimizon M_min. Nis nga zgjidhja ILS, që ta ketë menjëherë
       një zgjidhje të mirë (nisje e ngrohtë).
    7. Dritarja finale e çdo stacioni është nga mbërritja e tij e parë deri
       te e fundit.

Rezultati:
    M_min = 9.522 (60 minuta, seed 1, R = 0.5), e vlefshme edhe te ESA.
    Zgjidhja është te solutions/milp_i_perbashket.json. Është pak më e mirë
    se ILS (9.520). Në një provë me 1 minutë, kufiri i sipërm i HiGHS-it
    ishte 9.5545: me këtë rend stacionesh dhe kufij ±0.5 ditë, M_min nuk
    mund ta kalojë këtë numër.

Pse e përdorëm:
    Sepse kufijtë dhe asteroidet ndikojnë te njëri-tjetri. Kur i zgjedh bashkë,
    MILP gjen kombinime që kërkimi i dritareve me LP mund t'i humbasë.

Si ekzekutohet, nga rrënja e projektit (esa_udp.py e kërkon databazën te
./data/spoc/scheduling/candidates.txt):

    python src/milp_i_perbashket.py --minuta 60 --seed 0   # kërkimi
    python src/milp_i_perbashket.py --verifiko             # kontrollon zgjidhjen e ruajtur
"""
import argparse
import json
from bisect import bisect_right
from pathlib import Path

import highspy
import numpy as np
from scipy.sparse import coo_matrix

from evaluate import (DITE_MAX, N_ASTEROIDE, N_KOHE, N_MATERIALE, N_STACIONE,
                      build_x, evaluate, is_valid, load_data)
from ils import HENDEKU_ILS, kontrollo
from milp import MAX_MUNDESI

RRENJA = Path(__file__).resolve().parent.parent
RRUGA = RRENJA / "solutions" / "milp_i_perbashket.json"
RREZJA = 0.5              # sa ditë mund të lëvizë çdo kufi
GJYSMA = HENDEKU_ILS / 2  # kufiri është në mes të pushimit mes dy dritareve


def lexo_nisjen(rruga=RRENJA / "solutions" / "ils.json"):
    """Kthen (rendi, kufijte, caktimet) nga një zgjidhje e ruajtur.

    kufijte[k] është mesi i pushimit mes dritares k dhe k+1 sipas rendit.
    caktimet = {asteroid: (stacion, mundësi)}.
    """
    with open(rruga, encoding="utf-8") as f:
        return nga_x(json.load(f)["x"])


def nga_x(x):
    """Kthen (rendi, kufijte, caktimet) nga vektori x."""
    dritaret = [x[i:i + 2] for i in range(0, N_KOHE, 2)]
    rendi = sorted(range(1, N_STACIONE + 1), key=lambda s: dritaret[s - 1][0])
    kufijte = [(dritaret[s1 - 1][1] + dritaret[s2 - 1][0]) / 2
               for s1, s2 in zip(rendi, rendi[1:])]
    caktimet = {int(x[i]): (int(x[i + 1]), int(x[i + 2]))
                for i in range(N_KOHE, len(x), 3) if x[i + 1] != 0}
    return rendi, kufijte, caktimet


def ndertoj_modelin(rendi, kufijte, rrezja=RREZJA):
    """Ndërton modelin MILP; çdo kufi lëviz deri në "rrezja" ditë.

    Kthen (lp, mundesite, vendet):
      mundesite[j] = (a, s, o, t, masat) për kolonën j,
      vendet[k]    = listë e renditur e vendeve θ të kufirit k; kolonat e z
                     vijnë pas x-ve, dhe kolona e fundit është M_min.
    """
    pozita = {s: i for i, s in enumerate(rendi)}  # stacioni -> vendi në rend
    poshte = [k - rrezja for k in kufijte]
    lart = [k + rrezja for k in kufijte]

    # 1. Vendet e mundshme të çdo kufiri: aty ku hyn një mbërritje e stacionit majtas
    vendet = [set() for _ in kufijte]
    for stacionet in load_data().values():
        for s, lista in stacionet.items():
            k = pozita[s]
            if k == len(kufijte):  # stacioni i fundit s'ka kufi djathtas
                continue
            for o, opp in enumerate(lista, start=1):
                theta = opp[0] + GJYSMA
                if o <= MAX_MUNDESI and poshte[k] < theta <= lart[k]:
                    vendet[k].add(theta)
    vendet = [sorted(v) for v in vendet]

    # 2. Mbërritjet që mund të lejohen, me kushtet e tyre ndaj kufijve
    mundesite = []
    kushtet_majtas = []    # (j, kolona z): x_j <= z
    kushtet_djathtas = []  # (j, kolona z): x_j + z <= 1
    for a, stacionet in load_data().items():
        for s, lista in stacionet.items():
            k = pozita[s]
            for o, opp in enumerate(lista, start=1):
                t = opp[0]
                if o > MAX_MUNDESI or not 0 <= t <= DITE_MAX:
                    continue
                kz_djathtas = kz_majtas = None
                # Kufiri djathtas i stacionit (kufiri k): kufiri >= t + h/2
                if k < len(kufijte):
                    theta = t + GJYSMA
                    if theta > lart[k]:
                        continue
                    if theta > poshte[k]:
                        kz_djathtas = (k, bisect_right(vendet[k], theta) - 1)
                # Kufiri majtas i stacionit (kufiri k-1): kufiri <= t - h/2
                if k > 0:
                    theta = t - GJYSMA
                    if theta < poshte[k - 1]:
                        continue
                    # Vendi i parë djathtas θ: nëse kufiri arrin atje, mbërritja s'lejohet
                    i = bisect_right(vendet[k - 1], theta)
                    if i < len(vendet[k - 1]):
                        kz_majtas = (k - 1, i)
                j = len(mundesite)
                mundesite.append((a, s, o, t, opp[1:]))
                if kz_djathtas:
                    kushtet_majtas.append((j, kz_djathtas))
                if kz_majtas:
                    kushtet_djathtas.append((j, kz_majtas))

    # Kolonat: x (mundesite), pastaj z për çdo kufi, pastaj M_min
    n_x = len(mundesite)
    fillimi_z = np.cumsum([n_x] + [len(v) for v in vendet])
    n_kol = int(fillimi_z[-1]) + 1
    kol_m = n_kol - 1

    def kol_z(k, i):
        return int(fillimi_z[k]) + i

    rreshtat, kolonat, vlerat = [], [], []
    rr_poshte, rr_lart = [], []

    def shto_rresht(elementet, p, l):
        r = len(rr_poshte)
        for kol, v in elementet:
            rreshtat.append(r)
            kolonat.append(kol)
            vlerat.append(v)
        rr_poshte.append(p)
        rr_lart.append(l)

    # Çdo asteroid më së shumti një herë
    sipas_asteroidit = {}
    for j, (a, *_) in enumerate(mundesite):
        sipas_asteroidit.setdefault(a, []).append(j)
    for a in range(1, N_ASTEROIDE + 1):
        if a in sipas_asteroidit:
            shto_rresht([(j, 1.0) for j in sipas_asteroidit[a]], -highspy.kHighsInf, 1.0)

    # Stacioni × materiali: Σ masa·x - M_min >= 0
    for s in range(1, N_STACIONE + 1):
        for m in range(N_MATERIALE):
            el = [(j, masat[m]) for j, (_, s2, _, _, masat) in enumerate(mundesite)
                  if s2 == s and masat[m] > 0]
            shto_rresht(el + [(kol_m, -1.0)], 0.0, highspy.kHighsInf)

    # z monoton: z[k, θ1] - z[k, θ2] >= 0 për θ1 < θ2
    for k, v in enumerate(vendet):
        for i in range(len(v) - 1):
            shto_rresht([(kol_z(k, i), 1.0), (kol_z(k, i + 1), -1.0)],
                        0.0, highspy.kHighsInf)

    # Mbërritja e stacionit majtas: x - z <= 0
    for j, (k, i) in kushtet_majtas:
        shto_rresht([(j, 1.0), (kol_z(k, i), -1.0)], -highspy.kHighsInf, 0.0)
    # Mbërritja e stacionit djathtas: x + z <= 1
    for j, (k, i) in kushtet_djathtas:
        shto_rresht([(j, 1.0), (kol_z(k, i), 1.0)], -highspy.kHighsInf, 1.0)

    A = coo_matrix((vlerat, (rreshtat, kolonat)),
                   shape=(len(rr_poshte), n_kol)).tocsc()
    lp = highspy.HighsLp()
    lp.num_col_ = n_kol
    lp.num_row_ = len(rr_poshte)
    lp.sense_ = highspy.ObjSense.kMaximize
    lp.col_cost_ = np.append(np.zeros(n_kol - 1), 1.0)
    lp.col_lower_ = np.zeros(n_kol)
    lp.col_upper_ = np.append(np.ones(n_kol - 1), highspy.kHighsInf)
    lp.row_lower_ = np.array(rr_poshte)
    lp.row_upper_ = np.array(rr_lart)
    lp.integrality_ = ([highspy.HighsVarType.kInteger] * (n_kol - 1)
                       + [highspy.HighsVarType.kContinuous])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.num_col_ = n_kol
    lp.a_matrix_.num_row_ = len(rr_poshte)
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    return lp, mundesite, vendet


def nisja_e_ngrohte(mundesite, vendet, kufijte, caktimet, m_min):
    """Vlerat e kolonave për zgjidhjen e nisjes."""
    vlerat = [1.0 if caktimet.get(a) == (s, o) else 0.0
              for a, s, o, _, _ in mundesite]
    for k, v in enumerate(vendet):
        vlerat += [1.0 if theta <= kufijte[k] else 0.0 for theta in v]
    return vlerat + [m_min]


def zgjidh(minuta, seed):
    """Zgjidh modelin. Kthen (x, rezultati, gap, rendi, kufijte) ose None."""
    rendi, kufijte, caktimet_ils = lexo_nisjen()
    with open(RRENJA / "solutions" / "ils.json", encoding="utf-8") as f:
        m_ils = json.load(f)["M_min"]
    rezultati = zgjidh_modelin(rendi, kufijte, caktimet_ils, m_ils,
                               RREZJA, minuta, seed)
    if rezultati is None:
        return None
    x, rez, gap, kufijte_rinj = rezultati
    return x, rez, gap, rendi, kufijte_rinj


def zgjidh_modelin(rendi, kufijte, caktimet_nisje, m_nisje, rrezja, minuta, seed):
    """Ndërton dhe zgjidh modelin rreth kufijve të dhënë, me nisje të ngrohtë.

    Kthen (x, rezultati, gap, kufijte_rinj) ose None.
    """
    lp, mundesite, vendet = ndertoj_modelin(rendi, kufijte, rrezja)
    print(f"Modeli: {len(mundesite)} mbërritje, "
          f"{sum(len(v) for v in vendet)} vende kufijsh, {lp.num_row_} kufizime",
          flush=True)

    h = highspy.Highs()
    h.setOptionValue("time_limit", 60.0 * minuta)
    h.setOptionValue("random_seed", seed)
    h.passModel(lp)

    # Nisja e ngrohtë: HiGHS e ka që në fillim zgjidhjen e nisjes
    nisja = highspy.HighsSolution()
    nisja.col_value = nisja_e_ngrohte(mundesite, vendet, kufijte,
                                      caktimet_nisje, m_nisje)
    nisja.value_valid = True
    h.setSolution(nisja)
    h.run()

    vlerat = h.getSolution().col_value
    if h.getInfo().primal_solution_status != highspy.kSolutionStatusFeasible:
        return None
    caktimet = {a: (s, o) for j, (a, s, o, _, _) in enumerate(mundesite)
                if vlerat[j] > 0.5}

    # Dritarja e çdo stacioni: nga mbërritja e parë deri te e fundit
    kohet = {}
    for a, (s, o) in caktimet.items():
        kohet.setdefault(s, []).append(load_data()[a][s][o - 1][0])
    if len(kohet) < N_STACIONE:
        print("Një stacion mbeti pa asteroide")
        return None
    dritaret = [[min(kohet[s]), max(kohet[s])] for s in range(1, N_STACIONE + 1)]

    # Kufiri i zgjedhur: vendi më i djathtë me z = 1, ose fundi majtas
    kufijte_rinj = []
    kol = len(mundesite)
    for k, v in enumerate(vendet):
        zgjedhur = [theta for i, theta in enumerate(v) if vlerat[kol + i] > 0.5]
        kufijte_rinj.append(max(zgjedhur) if zgjedhur else kufijte[k] - rrezja)
        kol += len(v)

    x = build_x(dritaret, caktimet)
    return x, evaluate(x), h.getInfo().mip_gap, kufijte_rinj


def ruaj(zgjidhja, rruga=RRUGA):
    with open(rruga, "w", encoding="utf-8") as f:
        json.dump(zgjidhja, f)
    # E lexojmë përsëri nga skedari, për t'u siguruar që u ruajt saktë
    with open(rruga, encoding="utf-8") as f:
        assert evaluate(json.load(f)["x"]) == zgjidhja["rezultati"]
    print(f"U ruajt te {rruga}")


def verifiko(rruga=RRUGA):
    """Pa kërkim: lexon zgjidhjen e ruajtur dhe e kontrollon me ESA-n."""
    from esa_udp import udp  # importohet këtu, sepse lexon databazën menjëherë

    if not rruga.exists():
        print(f"Skedari {rruga.relative_to(RRENJA)} nuk ekziston. "
              f"Ekzekuto fillimisht kërkimin, p.sh. --minuta 60.")
        return
    with open(rruga, encoding="utf-8") as f:
        x = json.load(f)["x"]
    yni, esa = evaluate(x), udp.fitness(x)
    lb, ub = udp.get_bounds()
    brenda = all(p <= v <= l for p, v, l in zip(lb, x, ub))
    print(f"M_min = {-float(esa[0]):.6f} (ESA), {yni[0]:.6f} (ne)")
    print(f"E vlefshme: te ESA {'Po' if is_valid(esa) else 'Jo'}, "
          f"te ne {'Po' if is_valid(yni) else 'Jo'}, "
          f"brenda kufijve: {'Po' if brenda else 'Jo'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minuta", type=float, default=60,
                        help="sa minuta ka HiGHS për ta zgjidhur modelin")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verifiko", action="store_true",
                        help="pa kërkim: kontrollo zgjidhjen e ruajtur")
    args = parser.parse_args()

    load_data()
    if args.verifiko:
        return verifiko()

    rezultati = zgjidh(args.minuta, args.seed)
    if rezultati is None:
        print("Nuk u gjet zgjidhje e vlefshme")
        return
    x, rez, gap, rendi, kufijte = rezultati
    print(f"M_min = {rez[0]:.6f}   gap = {gap:.3%}")

    # Ruhet vetëm nëse kalon kontrollin dhe zgjidhjen e ruajtur më parë
    rekordi = None
    if RRUGA.exists():
        with open(RRUGA, encoding="utf-8") as f:
            rekordi = json.load(f)["M_min"]
    if not kontrollo(x, rez):
        print("Nuk u ruajt: kontrolli dështoi")
    elif rekordi is not None and rez[0] <= rekordi:
        print(f"Nuk u ruajt: {rez[0]:.6f} nuk e kalon {rekordi:.6f}")
    else:
        ruaj({"metoda": "milp_i_perbashket", "seed": args.seed,
              "minuta": args.minuta, "M_min": rez[0], "gap": gap,
              "rezultati": rez, "rendi": rendi, "kufijte": kufijte, "x": x})


if __name__ == "__main__":
    main()
