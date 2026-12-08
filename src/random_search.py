"""Random Search: provon zgjidhje krejt të rastit dhe mban më të mirën.

Çfarë bën:
    Krijon shumë zgjidhje me hamendje dhe ruan më të mirën. Është metoda më
    e thjeshtë, që na shërben si pikë krahasimi.

Si funksionon:
    1. Hap 12 stacionet me radhë të rastit, me dritare kohore të rastit.
    2. Çdo asteroidi i jep rastësisht një nga mbërritjet e lejuara.
    3. E vlerëson zgjidhjen.
    4. Nëse është më e mirë se e mëparshmja, e mban.
    5. E përsërit këtë 2000 herë.

Rezultati:
    M_min = 1.693. Shumica e provave marrin 0, sepse të paktën një stacion
    mbetet pa ndonjë material.

Pse e përdorëm:
    Që të shohim sa më mirë bëjnë metodat e zgjuara krahasuar me hamendjen.

Si ekzekutohet:  python src/random_search.py
"""
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # e ruajmë grafikun në skedar, pa hapur dritare
import matplotlib.pyplot as plt

from evaluate import (DITE_MAX, N_STACIONE, build_x, evaluate, is_valid,
                      load_data)

RRENJA = Path(__file__).resolve().parent.parent
HENDEKU = 1.001  # ESA kërkon hendek të paktën 1 ditë; 0.001 për siguri numerike


def random_windows(rng):
    """Kthen 12 dritare të rastit; elementi i-të i përket stacionit i+1."""
    # Rendi i rastit: cili stacion hapet i pari, i dyti, ...
    rendi = list(range(N_STACIONE))
    rng.shuffle(rendi)

    while True:
        # 11 pika e ndajnë [0, 80] në 12 pjesë
        pikat = sorted(rng.uniform(0, DITE_MAX) for _ in range(N_STACIONE - 1))
        # Dritarja fillon HENDEKU ditë pas pikës ku mbaroi e mëparshmja
        fillimet = [0.0] + [p + HENDEKU for p in pikat]
        mbarimet = pikat + [DITE_MAX]
        # Nëse dy pika janë shumë afër, s'ka vend për dritare: provojmë sërish
        if all(ti < tf for ti, tf in zip(fillimet, mbarimet)):
            break

    dritaret = [None] * N_STACIONE
    for stacioni, ti, tf in zip(rendi, fillimet, mbarimet):
        dritaret[stacioni] = [ti, tf]
    return dritaret


def random_assignment(dritaret, rng):
    """Zgjedh rastësisht një mundësi të lejuar për çdo asteroid.

    Kthen {asteroid: (stacion, mundesi)}; ata pa mundësi nuk përfshihen.
    """
    caktimet = {}
    for a, stacionet in load_data().items():
        te_lejuara = [
            (s, o)
            for s, lista in stacionet.items()
            for o, mundesia in enumerate(lista, start=1)
            if dritaret[s - 1][0] <= mundesia[0] <= dritaret[s - 1][1]
        ]
        if te_lejuara:
            caktimet[a] = rng.choice(te_lejuara)
    return caktimet


def random_search(n_iter=2000, seed=0):
    """Provon n_iter zgjidhje të rastit dhe mban më të mirën e vlefshme.

    Kthen (x, rezultati, historia); historia[i] është M_min më e mirë
    pas iterimit i+1 (None sa kohë s'është gjetur zgjidhje e vlefshme).
    """
    rng = random.Random(seed)  # i njëjti seed jep gjithmonë të njëjtin rezultat
    x_best, rez_best = None, None
    historia = []
    for _ in range(n_iter):
        dritaret = random_windows(rng)
        x = build_x(dritaret, random_assignment(dritaret, rng))
        rez = evaluate(x)
        if is_valid(rez) and (rez_best is None or rez[0] > rez_best[0]):
            x_best, rez_best = x, rez
        historia.append(rez_best[0] if rez_best else None)
    return x_best, rez_best, historia


def vizato(historite, rruga):
    """Grafiku i konvergjencës: një vijë për çdo seed."""
    ngjyrat = ["#257de0", "#f47230", "#00b894"]
    stilet = ["-", "--", "-."]  # vijat dallohen edhe pa ngjyra
    fig, ax = plt.subplots(figsize=(9, 5))
    for (seed, h), ngjyra, stili in zip(historite.items(), ngjyrat, stilet):
        vlerat = [float("nan") if v is None else v for v in h]
        ax.step(range(1, len(h) + 1), vlerat, where="post", lw=2,
                color=ngjyra, ls=stili, label=f"seed {seed}: {h[-1]:.3f}")
    ax.set_title("Random Search: M_min më e mirë e gjetur deri tani", loc="left")
    ax.set_xlabel("Iterimi")
    ax.set_ylabel("M_min")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(rruga, dpi=150)
    plt.close(fig)


def main():
    load_data()  # leximi i databazës të mos hyjë në kohën e seed-it të parë
    historite = {}
    me_e_mira = None  # (seed, x, rezultati)
    for seed in (0, 1, 2):
        fillimi = time.perf_counter()
        x, rez, historia = random_search(seed=seed)
        koha = time.perf_counter() - fillimi
        if rez is None:
            print(f"seed {seed}: asnjë zgjidhje e vlefshme   koha = {koha:.1f} s")
            continue
        historite[seed] = historia
        gjetur_ne = historia.index(rez[0]) + 1
        print(f"seed {seed}: M_min = {rez[0]:.6f}   koha = {koha:.1f} s   "
              f"(gjetur në iterimin {gjetur_ne})")
        if me_e_mira is None or rez[0] > me_e_mira[2][0]:
            me_e_mira = (seed, x, rez)

    if me_e_mira is None:
        return
    seed, x, rez = me_e_mira
    rruga = RRENJA / "solutions" / "random_search.json"
    with open(rruga, "w", encoding="utf-8") as f:
        json.dump({"metoda": "random_search", "seed": seed, "M_min": rez[0],
                   "rezultati": rez, "x": x}, f)

    # E lexojmë përsëri nga skedari, për t'u siguruar që u ruajt saktë
    with open(rruga, encoding="utf-8") as f:
        lexuar = evaluate(json.load(f)["x"])
    assert lexuar == rez and is_valid(lexuar)
    print(f"Më e mira: seed {seed}, {lexuar}, e vlefshme: {is_valid(lexuar)}")

    vizato(historite, RRENJA / "figures" / "07_random_search.png")


if __name__ == "__main__":
    main()
