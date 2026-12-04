"""Hibridi: kërkon dritaret me Simulated Annealing dhe i cakton asteroidet me MILP.

Çfarë bën:
    Bashkon dy metoda. Simulated Annealing kërkon dritare të mira. MILP
    cakton asteroidet në mënyrën më të mirë.

Si funksionon:
    1. Ndryshon pak dritaret, si te Simulated Annealing.
    2. I vlerëson me LP, versionin e shpejtë të MILP-së, në vend të Greedy-t.
    3. Mban 5 grupet më të mira të dritareve.
    4. Për secilin nga këto 5, zgjidh MILP-në e plotë dhe mban më të mirin.
    5. E ruan zgjidhjen vetëm nëse e pranon edhe kodi i ESA-s.

Rezultati:
    M_min = 9.398 me ekzekutimet a dhe b. Me kërkimin më të gjatë (profili c),
    M_min = 9.464: rezultati ynë më i mirë.

Pse e përdorëm:
    Sepse LP i vlerëson dritaret shumë më saktë se Greedy, ndaj kërkimi
    shkon në drejtimin e duhur.

Si ekzekutohet, nga rrënja e projektit (esa_udp.py e kërkon databazën te
./data/spoc/scheduling/candidates.txt):

    python src/hibrid.py                  # ekzekutimet a dhe b
    python src/hibrid.py --profili c --seeds 21 22 23
    python src/hibrid.py --nisja solutions/milp.json --iterime 5000 \\
        --t0 0.05 --t1 0.003 --seeds 7

Kur jepen disa seed-e, ato ekzekutohen njëkohësisht, një proces për secilin.
"""
import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # e ruajmë grafikun në skedar, pa hapur dritare
import matplotlib.pyplot as plt

from evaluate import N_KOHE, N_STACIONE, build_x, evaluate, is_valid, load_data
from greedy import dritare_sipas_mundesive
from hill_climbing import HAPI_MIN, fqinji, ndertoj_dritaret
from milp import milp_assignment
from simulated_annealing import HAPI_FTOHTE, HAPI_NXEHTE

RRENJA = Path(__file__).resolve().parent.parent
N_TE_MIRA = 5       # sa dritare i jepen MILP-së në fund

# Temperaturat e ekzekutimeve a dhe b u zgjodhën nga 600 lëvizje të rastit.
# Sa ulet LP kur lëvizja është e keqe:
#   nisja a: gjysma e uljeve janë nën 0.154
#   nisja b: një e katërta nën 0.077, 5% nën 0.015
T0_A = 0.15   # ulja 0.154 pranohet rreth 36% të rasteve: kërkim i gjerë
T0_B = 0.05   # ulja 0.077 pranohet rreth 21%: mos ta prishim nisjen e mirë
T1 = 0.003    # në fund ulja 0.015 pranohet rreth 0.7%

# Profilet: vlerat e gatshme për çdo lloj ekzekutimi.
# Te a dhe b, hapi i vogël mbetet HAPI_MIN (0.1 ditë), si te Hill Climbing.
# Te c, hapat janë shumë më të vegjël, sepse nisja është tashmë e mirë:
# hapi_min është 1/15 e hapi_max, pra 0.1 në fillim dhe 0.0033 në fund.
PROFILET = {
    "a": {"nisja": "greedy", "iterime": 8000, "t0": T0_A, "t1": T1,
          "hapi_nxehte": HAPI_NXEHTE, "hapi_ftohte": HAPI_FTOHTE,
          "hapi_min": HAPI_MIN, "koha_milp": 120, "progres": 1000,
          "seeds": [0]},
    "b": {"nisja": "solutions/milp.json", "iterime": 8000, "t0": T0_B,
          "t1": T1, "hapi_nxehte": HAPI_NXEHTE, "hapi_ftohte": HAPI_FTOHTE,
          "hapi_min": HAPI_MIN, "koha_milp": 120, "progres": 1000,
          "seeds": [1]},
    "c": {"nisja": "solutions/hibrid.json", "iterime": 20000, "t0": 0.01,
          "t1": 0.0005, "hapi_nxehte": 1.5, "hapi_ftohte": 0.05,
          "hapi_min": None, "koha_milp": 300, "progres": 2000,
          "seeds": [21, 22, 23]},
}


def vlera_lp(rendi, pikat):
    """Kthen LP-në e dritareve, ose None nëse dritaret nuk janë të vlefshme."""
    dritaret = ndertoj_dritaret(rendi, pikat)
    if dritaret is None:
        return None
    return milp_assignment(dritaret, relaksim=True)[0]


def lexo_nisjen(nisja):
    """Kthen (rendi, pikat) nga "greedy" ose nga një skedar .json zgjidhjeje."""
    if nisja == "greedy":
        return (list(range(1, N_STACIONE + 1)),
                [tf for _, tf in dritare_sipas_mundesive()[:-1]])
    rruga = Path(nisja)
    if not rruga.is_absolute():
        rruga = RRENJA / rruga
    with open(rruga, encoding="utf-8") as f:
        x = json.load(f)["x"]
    dritaret = [x[i:i + 2] for i in range(0, N_KOHE, 2)]
    rendi = sorted(range(1, N_STACIONE + 1), key=lambda s: dritaret[s - 1][0])
    # Pikat janë mbarimet e 11 dritareve të para
    return rendi, [dritaret[s - 1][1] for s in rendi[:-1]]


def sa_lp(rendi, pikat, emri, seed, iterime, t0, t1, hapi_nxehte, hapi_ftohte,
          hapi_min, progres):
    """SA me LP si fitness. Kthen (lista e më të mirave, historia).

    hapi_min=None do të thotë 1/15 e hapit maksimal të çastit.
    """
    rng = random.Random(seed)
    m = vlera_lp(rendi, pikat)
    # {LP e rrumbullakosur: (LP, rendi, pikat)}. Çelësi heq dyfishimet: lëvizje
    # të vogla shpesh lënë brenda të njëjtat mundësi dhe japin të njëjtën LP
    te_mirat = {round(m, 6): (m, rendi, pikat)}
    best = m
    historia = {"aktuale": [m], "me_e_mira": [m]}
    fillimi = time.perf_counter()

    for i in range(iterime):
        pjesa = i / max(iterime - 1, 1)
        T = t0 * (t1 / t0) ** pjesa
        hapi_max = hapi_nxehte * (hapi_ftohte / hapi_nxehte) ** pjesa
        h_min = hapi_max / 15 if hapi_min is None else hapi_min

        rendi_ri, pikat_reja = fqinji(rendi, pikat, rng, hapi_max, h_min)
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
        if (i + 1) % progres == 0:
            print(f"[{emri}] iterimi {i + 1}/{iterime}: LP aktual = {m:.4f}, "
                  f"LP më i mirë = {best:.4f}, T = {T:.5f}, "
                  f"koha = {time.perf_counter() - fillimi:.0f} s", flush=True)
    return sorted(te_mirat.values(), key=lambda v: v[0], reverse=True), historia


def ekzekuto(emri, seed, nisja, iterime, t0, t1, hapi_nxehte, hapi_ftohte,
             hapi_min, koha_milp, progres):
    """Një ekzekutim i plotë: SA me LP, pastaj MILP për 5 dritaret më të mira.

    Kthen (më e mira ose None, historia). Funksion më vete, që të mund të
    ekzekutohet në një proces tjetër.
    """
    load_data()
    rendi, pikat = lexo_nisjen(nisja)
    print(f"[{emri}] nisja: LP = {vlera_lp(rendi, pikat):.4f}", flush=True)
    te_mirat, historia = sa_lp(rendi, pikat, emri, seed, iterime, t0, t1,
                               hapi_nxehte, hapi_ftohte, hapi_min, progres)
    me_e_mira = None
    for lp, rendi_i, pikat_i in te_mirat:
        dritaret = ndertoj_dritaret(rendi_i, pikat_i)
        m, caktimet, gap = milp_assignment(dritaret, time_limit=koha_milp)
        if m is None:
            print(f"[{emri}]    LP = {lp:.4f}: MILP s'gjeti zgjidhje", flush=True)
            continue
        print(f"[{emri}]    LP = {lp:.4f}   MILP = {m:.6f}   gap = {gap:.3%}",
              flush=True)
        x = build_x(dritaret, caktimet)
        rez = evaluate(x)
        if is_valid(rez) and (me_e_mira is None or rez[0] > me_e_mira["M_min"]):
            me_e_mira = {"metoda": "hibrid", "nisja": nisja, "ekzekutimi": emri,
                         "seed": seed, "iterime": iterime, "T0": t0, "T1": t1,
                         "M_min": rez[0], "kufiri_lp": lp, "gap": gap,
                         "rezultati": rez, "rendi": rendi_i, "pikat": pikat_i,
                         "x": x}
    return me_e_mira, historia


def vizato(historite, titulli, rruga):
    """Një panel për çdo ekzekutim: LP aktuale dhe LP më e mirë."""
    fig, boshtet = plt.subplots(1, len(historite), figsize=(4 + 4 * len(historite), 4.8),
                                sharey=True, squeeze=False)
    boshtet = boshtet[0]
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
    fig.suptitle(titulli)
    # Legjenda poshtë grafikut, që të mos mbulojë vijat
    fig.legend(*boshtet[0].get_legend_handles_labels(), frameon=False,
               loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(rruga, dpi=150)
    plt.close(fig)


def kontrollo(zgjidhja):
    """True nëse zgjidhja është e vlefshme te ne, te ESA dhe brenda kufijve."""
    # Importohet këtu, sepse e lexon databazën menjëherë kur importohet
    from esa_udp import udp

    x, rez = zgjidhja["x"], zgjidhja["rezultati"]
    esa = udp.fitness(x)
    lb, ub = udp.get_bounds()
    brenda = all(p <= v <= l for p, v, l in zip(lb, x, ub))
    print(f"\nMë e mira: {zgjidhja['ekzekutimi']}, {rez}")
    print(f"ESA: M_min = {-esa[0]:.6f}, e vlefshme: {is_valid(esa)}, "
          f"brenda kufijve: {brenda}")
    return (evaluate(x) == rez and is_valid(rez) and is_valid(esa) and brenda
            and abs(rez[0] + esa[0]) <= 1e-4)


def ruaj(zgjidhja, rruga):
    with open(rruga, "w", encoding="utf-8") as f:
        json.dump(zgjidhja, f)
    # E lexojmë përsëri nga skedari, për t'u siguruar që u ruajt saktë
    with open(rruga, encoding="utf-8") as f:
        assert evaluate(json.load(f)["x"]) == zgjidhja["rezultati"]
    print(f"U ruajt te {rruga.relative_to(RRENJA)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profili", choices=sorted(PROFILET),
                        help="vlerat e gatshme; argumentet e tjera i ndryshojnë")
    parser.add_argument("--nisja", help='"greedy" ose rruga e një skedari .json')
    parser.add_argument("--iterime", type=int)
    parser.add_argument("--t0", type=float)
    parser.add_argument("--t1", type=float)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--hapi-nxehte", type=float,
                        help="zhvendosja më e madhe në fillim (ditë)")
    parser.add_argument("--hapi-ftohte", type=float,
                        help="zhvendosja më e madhe në fund (ditë)")
    parser.add_argument("--koha-milp", type=int, help="sekonda për çdo MILP")
    parser.add_argument("--progres", type=int, help="printo çdo kaq iterime")
    args = parser.parse_args()

    te_dhena = {k: v for k, v in vars(args).items()
                if k != "profili" and v is not None}
    if args.profili is None and not te_dhena:
        return main_ab()

    # Fillojmë nga profili (ose nga b, që ka vlera të arsyeshme për nisje të
    # mirë) dhe mbishkruajmë me çfarë u dha në komandë
    profili = args.profili or "b"
    cfg = {**PROFILET[profili], **te_dhena}
    seeds = cfg.pop("seeds")
    print(f"Profili {profili}: {cfg}, seed-et: {seeds}", flush=True)

    fillimi = time.perf_counter()
    with ProcessPoolExecutor(max_workers=len(seeds)) as pool:
        punet = {seed: pool.submit(ekzekuto, f"seed {seed}", seed, **cfg)
                 for seed in seeds}
        rezultatet = {seed: pune.result() for seed, pune in punet.items()}
    print(f"\nKoha gjithsej: {(time.perf_counter() - fillimi) / 60:.1f} min")

    for seed, (zgjidhja, _) in rezultatet.items():
        teksti = f"{zgjidhja['M_min']:.6f}" if zgjidhja else "asnjë e vlefshme"
        print(f"seed {seed}: M_min = {teksti}")
    te_vlefshme = [z for z, _ in rezultatet.values() if z is not None]
    if not te_vlefshme:
        print("Nuk u gjet zgjidhje e vlefshme")
        return
    me_e_mira = max(te_vlefshme, key=lambda z: z["M_min"])

    # Krahasohet me rekordin aktual te solutions/hibrid.json
    with open(RRENJA / "solutions" / "hibrid.json", encoding="utf-8") as f:
        rekordi = json.load(f)["M_min"]
    if not kontrollo(me_e_mira):
        print("Nuk u ruajt: kontrolli dështoi")
    elif me_e_mira["M_min"] <= rekordi:
        print(f"Nuk u ruajt: {me_e_mira['M_min']:.6f} nuk e kalon {rekordi:.6f}")
    else:
        print(f"Përmirësim: {rekordi:.6f} -> {me_e_mira['M_min']:.6f}")
        ruaj(me_e_mira, RRENJA / "solutions" / "hibrid_permiresuar.json")
        vizato({f"seed {s}": h for s, (_, h) in rezultatet.items()},
               f"Hibridi i përmirësuar (profili {profili})",
               RRENJA / "figures" / "16_hibrid_permiresuar.png")


def main_ab():
    """Ekzekutimet a dhe b, njëra pas tjetrës, si në versionin e parë."""
    historite = {}
    me_e_mira = None
    for emri, profili in (("a) nisja Greedy", "a"), ("b) nisja milp.json", "b")):
        cfg = dict(PROFILET[profili])
        seed = cfg.pop("seeds")[0]
        print(f"\n=== {emri} ===", flush=True)
        zgjidhja, historite[emri] = ekzekuto(emri, seed, **cfg)
        if zgjidhja and (me_e_mira is None or
                         zgjidhja["M_min"] > me_e_mira["M_min"]):
            me_e_mira = zgjidhja
    vizato(historite, "Hibridi: Simulated Annealing me LP",
           RRENJA / "figures" / "12_hibrid.png")

    if me_e_mira is None:
        print("Nuk u gjet zgjidhje e vlefshme")
    elif kontrollo(me_e_mira):
        ruaj(me_e_mira, RRENJA / "solutions" / "hibrid.json")
    else:
        print("Nuk u ruajt: kontrolli dështoi")


if __name__ == "__main__":
    main()
