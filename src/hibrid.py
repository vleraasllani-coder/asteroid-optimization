"""Hibridi: Simulated Annealing zgjedh dritaret sipas LP-së, MILP cakton në fund.

Ekzekutimi, nga rrënja e projektit:  python src/hibrid.py
(esa_udp.py e kërkon databazën te ./data/spoc/scheduling/candidates.txt)
"""
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # e ruajmë grafikun në skedar, pa hapur dritare
import matplotlib.pyplot as plt

from evaluate import N_KOHE, N_STACIONE, build_x, evaluate, is_valid, load_data
from greedy import dritare_sipas_mundesive
from hill_climbing import fqinji, ndertoj_dritaret
from milp import milp_assignment
from simulated_annealing import HAPI_FTOHTE, HAPI_NXEHTE

RRENJA = Path(__file__).resolve().parent.parent
N_ITER = 8000
N_TE_MIRA = 5       # sa dritare i jepen MILP-së në fund
KOHA_MILP = 120     # sekonda për secilën

# Temperaturat u zgjodhën nga 600 lëvizje të rastit te secila nisje.
# Sa ulet LP kur lëvizja është e keqe:
#   nisja a: gjysma e uljeve janë nën 0.154
#   nisja b: një e katërta nën 0.077, 5% nën 0.015
T0_A = 0.15   # ulja 0.154 pranohet rreth 36% të rasteve: kërkim i gjerë
T0_B = 0.05   # ulja 0.077 pranohet rreth 21%: mos ta prishim nisjen e mirë
T1 = 0.003    # në fund ulja 0.015 pranohet rreth 0.7%


def vlera_lp(rendi, pikat):
    """Kthen LP-në e dritareve, ose None nëse dritaret nuk janë të vlefshme."""
    dritaret = ndertoj_dritaret(rendi, pikat)
    if dritaret is None:
        return None
    return milp_assignment(dritaret, relaksim=True)[0]


def nisja_a():
    """Dritaret "sipas_mundesive" të Greedy-t, rendi 1..12."""
    return (list(range(1, N_STACIONE + 1)),
            [tf for _, tf in dritare_sipas_mundesive()[:-1]])


def nisja_b():
    """Dritaret e solutions/milp.json, të kthyera në (rendi, pikat)."""
    with open(RRENJA / "solutions" / "milp.json", encoding="utf-8") as f:
        x = json.load(f)["x"]
    dritaret = [x[i:i + 2] for i in range(0, N_KOHE, 2)]
    rendi = sorted(range(1, N_STACIONE + 1), key=lambda s: dritaret[s - 1][0])
    # Pikat janë mbarimet e 11 dritareve të para
    return rendi, [dritaret[s - 1][1] for s in rendi[:-1]]


def sa_lp(rendi, pikat, t0, seed, emri, n_iter=N_ITER):
    """SA me LP si fitness. Kthen (lista e më të mirave, historia)."""
    rng = random.Random(seed)
    m = vlera_lp(rendi, pikat)
    # {LP e rrumbullakosur: (LP, rendi, pikat)}. Çelësi heq dyfishimet: lëvizje
    # të vogla shpesh lënë brenda të njëjtat mundësi dhe japin të njëjtën LP
    te_mirat = {round(m, 6): (m, rendi, pikat)}
    best = m
    historia = {"aktuale": [m], "me_e_mira": [m]}
    fillimi = time.perf_counter()

    for i in range(n_iter):
        pjesa = i / max(n_iter - 1, 1)
        T = t0 * (T1 / t0) ** pjesa
        hapi_max = HAPI_NXEHTE * (HAPI_FTOHTE / HAPI_NXEHTE) ** pjesa

        rendi_ri, pikat_reja = fqinji(rendi, pikat, rng, hapi_max)
        prova = vlera_lp(rendi_ri, pikat_reja)
        if prova is not None:
            # Mbahen 5 më të mirat, edhe nëse SA nuk i pranon
            te_mirat.setdefault(round(prova, 6), (prova, rendi_ri, pikat_reja))
            if len(te_mirat) > N_TE_MIRA:
                del te_mirat[min(te_mirat)]
            best = max(best, prova)
            if prova >= m or rng.random() < math.exp((prova - m) / T):
                rendi, pikat, m = rendi_ri, pikat_reja, prova
        historia["aktuale"].append(m)
        historia["me_e_mira"].append(best)
        if (i + 1) % 1000 == 0:
            print(f"[{emri}] iterimi {i + 1}/{n_iter}: LP aktual = {m:.4f}, "
                  f"LP më i mirë = {best:.4f}, T = {T:.4f}, "
                  f"koha = {time.perf_counter() - fillimi:.0f} s", flush=True)
    return sorted(te_mirat.values(), key=lambda v: v[0], reverse=True), historia


def vizato(historite, rruga):
    """Një panel për çdo ekzekutim: LP aktuale dhe LP më e mirë."""
    fig, boshtet = plt.subplots(1, len(historite), figsize=(12, 4.8), sharey=True)
    for ax, (emri, h) in zip(boshtet, historite.items()):
        iterimet = range(len(h["aktuale"]))
        ax.plot(iterimet, h["aktuale"], color="#84b9f3", lw=1, label="LP aktual")
        ax.plot(iterimet, h["me_e_mira"], color="#1757ac", lw=2,
                label="LP më i mirë")
        ax.set_title(f"{emri}: {h['me_e_mira'][-1]:.3f}", loc="left")
        ax.set_xlabel("Iterimi")
        ax.set_xlim(left=0)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    boshtet[0].set_ylabel("LP (kufiri i sipërm i M_min)")
    fig.suptitle("Hibridi: Simulated Annealing me LP")
    # Legjenda poshtë grafikut, që të mos mbulojë vijat
    fig.legend(*boshtet[0].get_legend_handles_labels(), frameon=False,
               loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(rruga, dpi=150)
    plt.close(fig)


def main():
    # Importohet këtu, sepse e lexon databazën menjëherë kur importohet
    from esa_udp import udp

    load_data()
    ekzekutimet = [("a) nisja Greedy", nisja_a(), T0_A, 0),
                   ("b) nisja milp.json", nisja_b(), T0_B, 1)]
    historite = {}
    me_e_mira = None
    for emri, (rendi, pikat), t0, seed in ekzekutimet:
        print(f"\n=== {emri} ===", flush=True)
        te_mirat, historite[emri] = sa_lp(rendi, pikat, t0, seed, emri)
        # Grafiku ruhet pas çdo kërkimi me më shumë se një panel gati
        if len(historite) > 1:
            vizato(historite, RRENJA / "figures" / "12_hibrid.png")

        for lp, rendi_i, pikat_i in te_mirat:
            dritaret = ndertoj_dritaret(rendi_i, pikat_i)
            m, caktimet, gap = milp_assignment(dritaret, time_limit=KOHA_MILP)
            if m is None:
                print(f"   LP = {lp:.4f}: MILP s'gjeti zgjidhje", flush=True)
                continue
            print(f"   LP = {lp:.4f}   MILP = {m:.6f}   gap = {gap:.3%}",
                  flush=True)
            x = build_x(dritaret, caktimet)
            rez = evaluate(x)
            if is_valid(rez) and (me_e_mira is None or
                                  rez[0] > me_e_mira["M_min"]):
                me_e_mira = {"metoda": "hibrid", "nisja": emri, "seed": seed,
                             "M_min": rez[0], "kufiri_lp": lp, "gap": gap,
                             "rezultati": rez, "rendi": rendi_i,
                             "pikat": pikat_i, "x": x}

    if me_e_mira is None:
        print("Nuk u gjet zgjidhje e vlefshme")
        return
    # Ruhet vetëm nëse është e vlefshme te ne, te ESA dhe brenda kufijve
    x, rez = me_e_mira["x"], me_e_mira["rezultati"]
    esa = udp.fitness(x)
    lb, ub = udp.get_bounds()
    brenda = all(p <= v <= l for p, v, l in zip(lb, x, ub))
    njelloj = abs(rez[0] + esa[0]) <= 1e-4
    print(f"\nMë e mira: {me_e_mira['nisja']}, {rez}")
    print(f"ESA: M_min = {-esa[0]:.6f}, e vlefshme: {is_valid(esa)}, "
          f"brenda kufijve: {brenda}")
    if not (is_valid(rez) and is_valid(esa) and brenda and njelloj):
        print("Nuk u ruajt: kontrolli dështoi")
        return
    rruga = RRENJA / "solutions" / "hibrid.json"
    with open(rruga, "w", encoding="utf-8") as f:
        json.dump(me_e_mira, f)
    # E lexojmë përsëri nga skedari, për t'u siguruar që u ruajt saktë
    with open(rruga, encoding="utf-8") as f:
        assert evaluate(json.load(f)["x"]) == rez


if __name__ == "__main__":
    main()
