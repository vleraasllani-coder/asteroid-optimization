"""Greedy: ndërton zgjidhjen hap pas hapi, duke ndihmuar stacionin më të dobët.

Çfarë bën:
    Cakton asteroidet një nga një. Në çdo hap zgjedh atë që duket më e mira
    në atë çast, pa u kthyer më pas.

Si funksionon:
    1. I ndan 80 ditët në 12 dritare, një për çdo stacion. Dritaret e para
       janë më të gjata, sepse në fillim mbërrijnë pak asteroide.
    2. I rendit asteroidet: në fillim ata që kanë më pak mundësi.
    3. Çdo asteroid e dërgon atje ku ndihmon më shumë stacionin më të dobët.
    4. Nuk e ndryshon kurrë një zgjedhje të bërë.

Rezultati:
    M_min = 5.151, në më pak se një të dhjetën e sekondës.

Pse e përdorëm:
    Është shumë i shpejtë dhe jep një pikënisje të mirë për metodat e tjera.

Si ekzekutohet:  python src/greedy.py
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # e ruajmë grafikun në skedar, pa hapur dritare
import matplotlib.pyplot as plt

from evaluate import (DITE_MAX, N_MATERIALE, N_STACIONE, build_x, evaluate,
                      is_valid, load_data)

RRENJA = Path(__file__).resolve().parent.parent
HENDEKU = 1.001  # ESA kërkon hendek të paktën 1 ditë; 0.001 për siguri numerike


def dritare_te_barabarta():
    """Varianti a: 12 dritare me gjatësi të njëjtë, në rendin 1..12."""
    gjatesia = (DITE_MAX - (N_STACIONE - 1) * HENDEKU) / N_STACIONE
    dritaret = []
    for i in range(N_STACIONE):
        ti = i * (gjatesia + HENDEKU)
        # min() mbron nga gabimet e vogla të rrumbullakimit (p.sh. 80.00000001)
        dritaret.append([ti, min(ti + gjatesia, DITE_MAX)])
    return dritaret


def _kohet():
    """Kohët e mbërritjes të të gjitha mundësive, të renditura."""
    return sorted(mundesia[0] for stacionet in load_data().values()
                  for lista in stacionet.values() for mundesia in lista)


def dritare_sipas_mundesive():
    """Varianti b: çdo dritare përmban afërsisht po aq mundësi, në rendin 1..12.

    Numërohen mundësitë e TË GJITHA stacioneve që bien në atë periudhë.
    Hapim dritaret njëra pas tjetrës: secila mbyllet kur mbledh n mundësi.
    Kërkojmë n-në më të madhe për të cilën mbushen të 12 dritaret.
    """
    kohet = _kohet()

    def provo(n):
        # Kthen dritaret me nga n mundësi, ose None nëse s'mjaftojnë kohët
        dritaret, ti = [], 0.0
        for _ in range(N_STACIONE):
            mbetura = [t for t in kohet if t >= ti]
            if len(mbetura) < n:
                return None
            dritaret.append([ti, mbetura[n - 1]])
            ti = mbetura[n - 1] + HENDEKU
        dritaret[-1][1] = DITE_MAX  # e fundit zgjatet deri në fund
        return dritaret

    # Kërkim binar: n më i madh = dritare më të gjata
    poshte, lart = 1, len(kohet) // N_STACIONE
    while poshte < lart:
        mes = (poshte + lart + 1) // 2
        if provo(mes):
            poshte = mes
        else:
            lart = mes - 1
    return provo(poshte)


def mundesite_e_lejuara(dritaret):
    """Kthen {asteroid: [(stacion, mundesi, masat), ...]} brenda dritareve."""
    return {
        a: [(s, o, mundesia[1:])
            for s, lista in stacionet.items()
            for o, mundesia in enumerate(lista, start=1)
            if dritaret[s - 1][0] <= mundesia[0] <= dritaret[s - 1][1]]
        for a, stacionet in load_data().items()
    }


def greedy_assignment(dritaret):
    """Kthen {asteroid: (stacion, mundesi)}; zgjedhjet nuk ndryshohen më pas."""
    lejuar = mundesite_e_lejuara(dritaret)
    masat = [[0.0] * N_MATERIALE for _ in range(N_STACIONE)]
    caktimet = {}

    # Asteroidet me më pak zgjedhje të parët; në barazim vendos ID-ja
    for a in sorted(lejuar, key=lambda a: (len(lejuar[a]), a)):
        if not lejuar[a]:
            continue  # asnjë mundësi: mbetet i pacaktuar

        minimumet = [min(m) for m in masat]

        def vleresimi(zgjedhja):
            s, _, masa = zgjedhja
            i = s - 1
            # Minimumi global pas shtimit: ndryshon vetëm stacioni i zgjedhur
            min_stacioni = min(v + d for v, d in zip(masat[i], masa))
            min_global = min(min_stacioni, *(minimumet[k]
                             for k in range(N_STACIONE) if k != i))
            # Barazimi: masa që i jepet materialit më të dobët të stacionit
            me_i_dobeti = masat[i].index(minimumet[i])
            return (min_global, masa[me_i_dobeti])

        s, o, masa = max(lejuar[a], key=vleresimi)
        caktimet[a] = (s, o)
        for m in range(N_MATERIALE):
            masat[s - 1][m] += masa[m]
    return caktimet


def masat_minimale(caktimet):
    """Për çdo stacion kthen masën e materialit të tij më të dobët."""
    db = load_data()
    masat = [[0.0] * N_MATERIALE for _ in range(N_STACIONE)]
    for a, (s, o) in caktimet.items():
        for m in range(N_MATERIALE):
            masat[s - 1][m] += db[a][s][o - 1][m + 1]
    return [min(m) for m in masat]


def vizato(minimale, M_min, varianti, rruga):
    """Shtylla për çdo stacion dhe vijë horizontale te M_min."""
    fig, ax = plt.subplots(figsize=(9, 5))
    shtyllat = ax.bar(range(1, N_STACIONE + 1), minimale, width=0.65,
                      color="#257de0")
    ax.bar_label(shtyllat, fmt="%.2f", padding=3, color="#666666", fontsize=9)
    ax.axhline(M_min, color="#191919", lw=1.5, ls="--",
               label=f"M_min = {M_min:.3f}")
    ax.set_title(f"Greedy ({varianti}): masa e materialit më të dobët "
                 "për çdo stacion", loc="left")
    ax.set_xlabel("Stacioni")
    ax.set_ylabel("Masa minimale")
    ax.set_xticks(range(1, N_STACIONE + 1))
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    # Legjenda mbi grafik, që të mos mbulojë shtyllat
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.04))
    fig.tight_layout()
    fig.savefig(rruga, dpi=150)
    plt.close(fig)


def main():
    load_data()  # leximi i databazës të mos hyjë në kohën e variantit të parë
    variantet = {"barabarta": dritare_te_barabarta,
                 "sipas_mundesive": dritare_sipas_mundesive}
    me_i_miri = None  # (varianti, x, rezultati, caktimet)
    for varianti, krijo_dritaret in variantet.items():
        fillimi = time.perf_counter()
        dritaret = krijo_dritaret()
        caktimet = greedy_assignment(dritaret)
        koha = time.perf_counter() - fillimi

        x = build_x(dritaret, caktimet)
        rez = evaluate(x)
        print(f"{varianti}: M_min = {rez[0]:.6f}   koha = {koha:.3f} s   "
              f"e vlefshme: {is_valid(rez)}   {rez}")

        # Detaje për çdo stacion, që rezultati të kuptohet
        kohet = _kohet()
        minimale = masat_minimale(caktimet)
        lejuar = mundesite_e_lejuara(dritaret)
        print(f"   asteroide të caktuara: {len(caktimet)}")
        print("   st   dritarja          mundësi(gjithsej)  mundësi(stacioni)"
              "  caktuar  masa_min")
        for s, (ti, tf) in enumerate(dritaret, start=1):
            gjithsej = sum(ti <= t <= tf for t in kohet)
            te_vetat = sum(z[0] == s for lista in lejuar.values() for z in lista)
            caktuar = sum(c[0] == s for c in caktimet.values())
            print(f"   {s:2d}   [{ti:6.2f}, {tf:6.2f}]  {gjithsej:17d}"
                  f"  {te_vetat:17d}  {caktuar:7d}  {minimale[s - 1]:8.3f}")

        if is_valid(rez) and (me_i_miri is None or rez[0] > me_i_miri[2][0]):
            me_i_miri = (varianti, x, rez, caktimet)

    if me_i_miri is None:
        return
    varianti, x, rez, caktimet = me_i_miri
    rruga = RRENJA / "solutions" / "greedy.json"
    with open(rruga, "w", encoding="utf-8") as f:
        json.dump({"metoda": "greedy", "varianti": varianti, "M_min": rez[0],
                   "rezultati": rez, "x": x}, f)

    # E lexojmë përsëri nga skedari, për t'u siguruar që u ruajt saktë
    with open(rruga, encoding="utf-8") as f:
        lexuar = evaluate(json.load(f)["x"])
    assert lexuar == rez and is_valid(lexuar)
    print(f"Më i miri: {varianti}, M_min = {lexuar[0]:.6f}")

    minimale = masat_minimale(caktimet)
    assert abs(min(minimale) - rez[0]) < 1e-9
    vizato(minimale, rez[0], varianti, RRENJA / "figures" / "08_greedy.png")


if __name__ == "__main__":
    main()
