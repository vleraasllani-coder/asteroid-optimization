"""Hill Climbing: përmirëson zgjidhjen me ndryshime të vogla.

Çfarë bën:
    Nis nga zgjidhja e Greedy-t dhe provon ndryshime të vogla. Mban vetëm
    ato që nuk e përkeqësojnë zgjidhjen, si dikush që ngjitet në kodër dhe
    nuk bën kurrë hap poshtë.

Si funksionon:
    1. Nis nga dritaret e Greedy-t.
    2. Bën një ndryshim të vogël: zhvendos pak kufirin mes dy dritareve,
       ose u ndërron radhën dy stacioneve.
    3. I cakton asteroidet me Greedy dhe e vlerëson zgjidhjen.
    4. Nëse nuk doli më keq, e mban. Përndryshe kthehet mbrapsht.
    5. E përsërit këtë 3000 herë.

Rezultati:
    M_min = 7.912. Pastaj ngec, sepse çdo ndryshim i vogël e përkeqëson.

Pse e përdorëm:
    Është mënyra më e thjeshtë për të përmirësuar një zgjidhje ekzistuese.

Si ekzekutohet:  python src/hill_climbing.py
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
from greedy import HENDEKU, dritare_sipas_mundesive, greedy_assignment

RRENJA = Path(__file__).resolve().parent.parent
HAPI_MIN, HAPI_MAX = 0.1, 2.0  # sa ditë zhvendoset një pikë ndarëse


def ndertoj_dritaret(rendi, pikat, hendeku=HENDEKU):
    """Kthen dritaret sipas stacionit, ose None nëse pikat s'lejojnë dritare.

    rendi[k] = stacioni (1..12) që hapet i k-ti
    pikat    = 11 pikat ku mbarojnë 11 dritaret e para
    hendeku  = pushimi mes dy dritareve (ESA kërkon të paktën 1 ditë)
    """
    fillimet = [0.0] + [p + hendeku for p in pikat]
    mbarimet = list(pikat) + [DITE_MAX]
    if any(ti >= tf for ti, tf in zip(fillimet, mbarimet)):
        return None
    dritaret = [None] * N_STACIONE
    for stacioni, ti, tf in zip(rendi, fillimet, mbarimet):
        dritaret[stacioni - 1] = [ti, tf]
    return dritaret


def vlereso(rendi, pikat):
    """Kthen (x, rezultati), ose None nëse zgjidhja nuk është e vlefshme."""
    dritaret = ndertoj_dritaret(rendi, pikat)
    if dritaret is None:
        return None
    x = build_x(dritaret, greedy_assignment(dritaret))
    rez = evaluate(x)
    return (x, rez) if is_valid(rez) else None


def fqinji(rendi, pikat, rng, hapi_max=HAPI_MAX, hapi_min=HAPI_MIN):
    """Bën një ndryshim të vogël të rastit dhe kthen (rendi, pikat) të rinj.

    hapi_max, hapi_min: zhvendosja më e madhe dhe më e vogël e një pike
    (Simulated Annealing dhe hibridi i ndryshojnë)
    """
    rendi, pikat = list(rendi), list(pikat)  # kopje, që e vjetra të mos prishet
    if rng.random() < 0.5:
        # a) zhvendos një pikë ndarëse majtas ose djathtas
        i = rng.randrange(len(pikat))
        pikat[i] += rng.choice((-1, 1)) * rng.uniform(hapi_min, hapi_max)
    else:
        # b) ndërro vendet e dy stacioneve në rend
        i, j = rng.sample(range(N_STACIONE), 2)
        rendi[i], rendi[j] = rendi[j], rendi[i]
    return rendi, pikat


def hill_climbing(n_iter=3000, seed=0):
    """Kthen (x, rezultati, rendi, pikat, historia).

    historia[0] është pika e nisjes, historia[i] M_min pas iterimit i.
    """
    rng = random.Random(seed)
    # Nisja: dritaret e Greedy-t janë në rendin 1..12, pra pikat janë mbarimet
    rendi = list(range(1, N_STACIONE + 1))
    pikat = [tf for _, tf in dritare_sipas_mundesive()[:-1]]
    x, rez = vlereso(rendi, pikat)
    historia = [rez[0]]

    for _ in range(n_iter):
        rendi_ri, pikat_reja = fqinji(rendi, pikat, rng)
        prova = vlereso(rendi_ri, pikat_reja)
        # Pranohet vetëm nëse M_min rritet ose mbetet e njëjtë
        if prova is not None and prova[1][0] >= rez[0]:
            rendi, pikat = rendi_ri, pikat_reja
            x, rez = prova
        historia.append(rez[0])
    return x, rez, rendi, pikat, historia


def vizato(historite, rruga):
    """Grafiku i konvergjencës: një vijë për çdo seed."""
    ngjyrat = ["#257de0", "#f47230", "#00b894"]
    stilet = ["-", "--", "-."]  # vijat dallohen edhe pa ngjyra
    fig, ax = plt.subplots(figsize=(9, 5))
    for (seed, h), ngjyra, stili in zip(historite.items(), ngjyrat, stilet):
        ax.step(range(len(h)), h, where="post", lw=2, color=ngjyra, ls=stili,
                label=f"seed {seed}: {h[-1]:.3f}")
    nisja = next(iter(historite.values()))[0]
    ax.axhline(nisja, color="#666666", lw=1, ls=":",
               label=f"nisja (Greedy): {nisja:.3f}")
    ax.set_title("Hill Climbing: M_min gjatë kërkimit", loc="left")
    ax.set_xlabel("Iterimi")
    ax.set_ylabel("M_min")
    ax.set_xlim(left=0)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    # Legjenda poshtë grafikut, që të mos mbulojë vijat
    fig.legend(frameon=False, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(rruga, dpi=150)
    plt.close(fig)


def main():
    load_data()  # leximi i databazës të mos hyjë në kohën e seed-it të parë
    historite = {}
    me_e_mira = None
    for seed in (0, 1, 2):
        fillimi = time.perf_counter()
        x, rez, rendi, pikat, historia = hill_climbing(seed=seed)
        koha = time.perf_counter() - fillimi
        historite[seed] = historia
        rritje = sum(b > a for a, b in zip(historia, historia[1:]))
        print(f"seed {seed}: M_min = {rez[0]:.6f}   koha = {koha:.1f} s   "
              f"përmirësime = {rritje}, i fundit në iterimin "
              f"{historia.index(rez[0])}")
        print(f"   rendi: {rendi}")
        if me_e_mira is None or rez[0] > me_e_mira["M_min"]:
            me_e_mira = {"metoda": "hill_climbing", "seed": seed,
                         "M_min": rez[0], "rezultati": rez, "rendi": rendi,
                         "pikat": pikat, "x": x}

    rruga = RRENJA / "solutions" / "hill_climbing.json"
    with open(rruga, "w", encoding="utf-8") as f:
        json.dump(me_e_mira, f)

    # E lexojmë përsëri nga skedari, për t'u siguruar që u ruajt saktë
    with open(rruga, encoding="utf-8") as f:
        lexuar = evaluate(json.load(f)["x"])
    assert lexuar == me_e_mira["rezultati"] and is_valid(lexuar)
    print(f"Më e mira: seed {me_e_mira['seed']}, {lexuar}, e vlefshme: True")

    vizato(historite, RRENJA / "figures" / "09_hill_climbing.png")


if __name__ == "__main__":
    main()
