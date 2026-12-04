"""Simulated Annealing: si Hill Climbing, por ndonjëherë pranon edhe hapa më të këqij.

Çfarë bën:
    Përmirëson zgjidhjen me ndryshime të vogla. Ndryshe nga Hill Climbing,
    ndonjëherë pranon edhe një hap më të keq, që të mos ngecë.

Si funksionon:
    1. Nis nga dritaret e Greedy-t.
    2. Bën një ndryshim të vogël dhe e vlerëson zgjidhjen.
    3. Nëse doli më mirë, e pranon. Nëse doli më keq, e pranon ndonjëherë.
    4. Një vlerë e quajtur "temperaturë" vendos sa shpesh. Në fillim është
       e lartë, ndaj kërkimi është i lirë. Pastaj bie, dhe kërkimi bëhet
       më i kujdesshëm.
    5. Ruan gjithmonë zgjidhjen më të mirë që ka parë.

Rezultati:
    M_min = 7.836 me 3000 hapa. Me 10 seed-e të tjera, mesatarisht
    pak më mirë se Hill Climbing.

Pse e përdorëm:
    Për të parë nëse pranimi i hapave të këqij ndihmon të dalim nga një
    zgjidhje ku jemi ngecur.

Si ekzekutohet:  python src/simulated_annealing.py
"""
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # e ruajmë grafikun në skedar, pa hapur dritare
import matplotlib.pyplot as plt

from evaluate import N_STACIONE, evaluate, is_valid, load_data
from greedy import dritare_sipas_mundesive
from hill_climbing import fqinji, vlereso

RRENJA = Path(__file__).resolve().parent.parent

# Temperaturat u zgjodhën nga matja e 600 lëvizjeve të rastit:
#   afër nisjes, gjysma e rënieve të M_min janë nën 0.43;
#   afër një zgjidhjeje të mirë, 5% e rënieve janë nën 0.105.
T0 = 0.3   # në fillim: rënia 0.43 pranohet me probabilitet rreth 24%
T1 = 0.02  # në fund: rënia 0.105 pranohet me probabilitet rreth 0.5%

# Zhvendosja më e madhe e një pike ndarëse, në ditë
HAPI_NXEHTE = 4.0   # kur T = T0
HAPI_FTOHTE = 0.5   # kur T = T1


def simulated_annealing(n_iter=3000, seed=0, t0=T0, t1=T1):
    """Kthen (më e mira, historia).

    më e mira: fjalor me x, rezultati, rendi, pikat
    historia : fjalor me listat "aktuale", "me_e_mira" dhe "temperatura"
    """
    rng = random.Random(seed)
    # E njëjta nisje si Hill Climbing: dritaret e Greedy-t, rendi 1..12
    rendi = list(range(1, N_STACIONE + 1))
    pikat = [tf for _, tf in dritare_sipas_mundesive()[:-1]]
    x, rez = vlereso(rendi, pikat)
    m = rez[0]  # M_min e zgjidhjes ku jemi tani
    best = {"x": x, "rezultati": rez, "rendi": rendi, "pikat": pikat}
    historia = {"aktuale": [m], "me_e_mira": [m], "temperatura": [t0]}

    for i in range(n_iter):
        # pjesa shkon nga 0 në 1; T bie gjeometrikisht nga t0 në t1
        pjesa = i / max(n_iter - 1, 1)
        T = t0 * (t1 / t0) ** pjesa
        hapi_max = HAPI_NXEHTE * (HAPI_FTOHTE / HAPI_NXEHTE) ** pjesa

        rendi_ri, pikat_reja = fqinji(rendi, pikat, rng, hapi_max)
        prova = vlereso(rendi_ri, pikat_reja)
        if prova is not None:
            delta = prova[1][0] - m
            # Më mirë ose njësoj: pranohet. Më keq: pranohet me fat
            if delta >= 0 or rng.random() < math.exp(delta / T):
                rendi, pikat, m = rendi_ri, pikat_reja, prova[1][0]
                # Ku jemi tani mund të përkeqësohet, më e mira ruhet veç
                if m > best["rezultati"][0]:
                    best = {"x": prova[0], "rezultati": prova[1],
                            "rendi": rendi, "pikat": pikat}
        historia["aktuale"].append(m)
        historia["me_e_mira"].append(best["rezultati"][0])
        historia["temperatura"].append(T)
    return best, historia


def vizato(historia, seed, rruga):
    """M_min aktuale dhe më e mira (majtas), temperatura (boshti djathtas)."""
    iterimet = range(len(historia["aktuale"]))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    boshti_t = ax.twinx()
    vijat = [
        *ax.plot(iterimet, historia["aktuale"], color="#84b9f3", lw=1,
                 label="M_min aktuale"),
        *ax.plot(iterimet, historia["me_e_mira"], color="#1757ac", lw=2,
                 label=f"M_min më e mirë: {historia['me_e_mira'][-1]:.3f}"),
        *boshti_t.plot(iterimet, historia["temperatura"], color="#f47230",
                       lw=1.5, ls="--", label="Temperatura (boshti djathtas)"),
    ]
    ax.set_title(f"Simulated Annealing, seed {seed}", loc="left")
    ax.set_xlabel("Iterimi")
    ax.set_ylabel("M_min")
    boshti_t.set_ylabel("Temperatura")
    boshti_t.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    boshti_t.spines["top"].set_visible(False)
    # Legjenda poshtë grafikut, që të mos mbulojë vijat
    fig.legend(handles=vijat, frameon=False, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(rruga, dpi=150)
    plt.close(fig)


def main():
    load_data()  # leximi i databazës të mos hyjë në kohën e seed-it të parë
    me_e_mira = None  # (seed, best, historia)
    for seed in (0, 1, 2):
        fillimi = time.perf_counter()
        best, historia = simulated_annealing(seed=seed)
        koha = time.perf_counter() - fillimi
        m = best["rezultati"][0]
        akt = historia["aktuale"]
        ulje = sum(b < a for a, b in zip(akt, akt[1:]))
        print(f"seed {seed}: M_min = {m:.6f}   koha = {koha:.1f} s   "
              f"hapa poshtë = {ulje}, më e mira në iterimin "
              f"{historia['me_e_mira'].index(m)}")
        if me_e_mira is None or m > me_e_mira[1]["rezultati"][0]:
            me_e_mira = (seed, best, historia)

    seed, best, historia = me_e_mira
    rez = best["rezultati"]
    rruga = RRENJA / "solutions" / "simulated_annealing.json"
    with open(rruga, "w", encoding="utf-8") as f:
        json.dump({"metoda": "simulated_annealing", "seed": seed,
                   "M_min": rez[0], "T0": T0, "T1": T1, **best}, f)

    # E lexojmë përsëri nga skedari, për t'u siguruar që u ruajt saktë
    with open(rruga, encoding="utf-8") as f:
        lexuar = evaluate(json.load(f)["x"])
    assert lexuar == rez and is_valid(lexuar)
    print(f"Më e mira: seed {seed}, {lexuar}, e vlefshme: True")

    vizato(historia, seed, RRENJA / "figures" / "10_simulated_annealing.png")


if __name__ == "__main__":
    main()
