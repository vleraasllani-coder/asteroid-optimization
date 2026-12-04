"""Genetic Algorithm: përmirëson një grup zgjidhjesh, si te evolucioni.

Çfarë bën:
    Mban 30 zgjidhje njëherësh. Të mirat përzihen me njëra-tjetrën dhe
    krijojnë zgjidhje të reja, si prindërit dhe fëmijët.

Si funksionon:
    1. Krijon 30 zgjidhje: atë të Greedy-t dhe 29 variante të saj.
    2. Zgjedh prindërit me "turne": merr 3 zgjidhje rastësisht dhe mban
       më të mirën.
    3. Përzien dy prindër dhe krijon një fëmijë me pjesë nga të dy.
    4. Ndonjëherë i bën fëmijës një ndryshim të vogël të rastit.
    5. 2 zgjidhjet më të mira kalojnë pa ndryshim. E përsërit këtë për
       100 gjenerata.

Rezultati:
    M_min = 8.140, më i miri nga metodat që caktojnë asteroidet me Greedy.
    Me 10 seed-e të tjera, mesatarja doli më e ulët.

Pse e përdorëm:
    Për të provuar një metodë që kërkon me shumë zgjidhje njëherësh.

Si ekzekutohet, nga rrënja e projektit:  python src/genetic_algorithm.py
(esa_udp.py e kërkon databazën te ./data/spoc/scheduling/candidates.txt)
"""
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # e ruajmë grafikun në skedar, pa hapur dritare
import matplotlib.pyplot as plt

from evaluate import N_STACIONE, evaluate, is_valid, load_data
from greedy import dritare_sipas_mundesive
from hill_climbing import fqinji, ndertoj_dritaret, vlereso

RRENJA = Path(__file__).resolve().parent.parent

POPULLSIA = 30
GJENERATAT = 100
TURNEU = 3          # sa individë garojnë në çdo turne
P_MUTACION = 0.3
ELITA = 2           # sa më të mirë kalojnë pa ndryshim
PROVA_KRYQEZIM = 10  # sa herë provohet kryqëzimi para se të merret një prind
MUTACIONE_NISJE = 5  # deri sa mutacione merr një variant në fillim


def krijo_individ(rendi, pikat):
    """Vlerëson individin dhe e kthen si fjalor (fitness 0 nëse s'vlen)."""
    prova = vlereso(rendi, pikat)
    return {"rendi": rendi, "pikat": pikat,
            "fitness": prova[1][0] if prova is not None else 0.0}


def popullsia_fillestare(rng):
    """Dritaret e Greedy-t + 29 variante të tyre me mutacione të rastit."""
    rendi0 = list(range(1, N_STACIONE + 1))
    pikat0 = [tf for _, tf in dritare_sipas_mundesive()[:-1]]
    popullsia = [krijo_individ(rendi0, pikat0)]
    while len(popullsia) < POPULLSIA:
        rendi, pikat = rendi0, pikat0
        for _ in range(rng.randint(1, MUTACIONE_NISJE)):
            rendi, pikat = fqinji(rendi, pikat, rng)
        popullsia.append(krijo_individ(rendi, pikat))
    return popullsia


def turne(popullsia, rng):
    """Zgjedh 3 individë të rastit dhe kthen më të mirin prej tyre."""
    return max(rng.sample(popullsia, TURNEU), key=lambda ind: ind["fitness"])


def order_crossover(a, b, rng):
    """OX: një copë merret nga a, pjesa tjetër plotësohet në rendin e b-së.

    Çdo stacion del saktësisht një herë, pra fëmija është permutacion.
    """
    n = len(a)
    i, j = sorted(rng.sample(range(n + 1), 2))
    femija = [None] * n
    femija[i:j] = a[i:j]
    copa = set(a[i:j])
    # Nisim pas copës dhe rrotullohemi në fillim kur arrijmë fundin
    te_tjeret = [b[(j + k) % n] for k in range(n) if b[(j + k) % n] not in copa]
    vendet = [(j + k) % n for k in range(n - (j - i))]
    for vendi, stacioni in zip(vendet, te_tjeret):
        femija[vendi] = stacioni
    return femija


def kryqezo_pikat(a, b, rng):
    """Për çdo pikë merr vlerën e a-së, të b-së ose mesataren; pastaj rendit."""
    return sorted(rng.choice((p, q, (p + q) / 2)) for p, q in zip(a, b))


def kryqezo(prindi1, prindi2, rng):
    """Kthen (rendi, pikat) të fëmijës, ose të prindit 1 nëse s'del i vlefshëm."""
    for _ in range(PROVA_KRYQEZIM):
        rendi = order_crossover(prindi1["rendi"], prindi2["rendi"], rng)
        pikat = kryqezo_pikat(prindi1["pikat"], prindi2["pikat"], rng)
        # Kontroll i shpejtë: vetëm dritaret, pa llogaritur M_min
        if ndertoj_dritaret(rendi, pikat) is not None:
            return rendi, pikat
    return prindi1["rendi"], prindi1["pikat"]


def genetic_algorithm(gjeneratat=GJENERATAT, seed=0):
    """Kthen (individi më i mirë, historia, numri i vlerësimeve)."""
    rng = random.Random(seed)
    popullsia = popullsia_fillestare(rng)
    vleresime = len(popullsia)
    historia = {"me_i_miri": [], "mesatarja": []}

    def shenoj():
        # Renditja i vë më të mirët në krye (na duhet edhe për elitën)
        popullsia.sort(key=lambda ind: ind["fitness"], reverse=True)
        historia["me_i_miri"].append(popullsia[0]["fitness"])
        historia["mesatarja"].append(
            sum(ind["fitness"] for ind in popullsia) / len(popullsia))

    shenoj()
    for _ in range(gjeneratat):
        e_reja = popullsia[:ELITA]  # elita kalon direkt, pa u vlerësuar sërish
        while len(e_reja) < POPULLSIA:
            rendi, pikat = kryqezo(turne(popullsia, rng),
                                   turne(popullsia, rng), rng)
            if rng.random() < P_MUTACION:
                rendi, pikat = fqinji(rendi, pikat, rng)
            e_reja.append(krijo_individ(rendi, pikat))
            vleresime += 1
        popullsia = e_reja
        shenoj()
    return popullsia[0], historia, vleresime


def vizato(historite, rruga):
    """Një panel për çdo seed: më i miri dhe mesatarja e popullsisë."""
    fig, boshtet = plt.subplots(1, len(historite), figsize=(12, 4.8), sharey=True)
    for ax, (seed, h) in zip(boshtet, historite.items()):
        gjeneratat = range(len(h["me_i_miri"]))
        ax.plot(gjeneratat, h["me_i_miri"], color="#257de0", lw=2,
                label="Më i miri")
        ax.plot(gjeneratat, h["mesatarja"], color="#f47230", lw=2, ls="--",
                label="Mesatarja e popullsisë")
        ax.set_title(f"seed {seed}: {h['me_i_miri'][-1]:.3f}", loc="left")
        ax.set_xlabel("Gjenerata")
        ax.set_xlim(left=0)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    boshtet[0].set_ylabel("M_min")
    boshtet[0].set_ylim(bottom=0)
    fig.suptitle("Genetic Algorithm: M_min për çdo gjeneratë")
    # Legjenda poshtë grafikut, që të mos mbulojë vijat
    fig.legend(*boshtet[0].get_legend_handles_labels(), frameon=False,
               loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(rruga, dpi=150)
    plt.close(fig)


def main():
    # Importohet këtu, sepse e lexon databazën menjëherë kur importohet
    from esa_udp import udp

    load_data()  # leximi i databazës të mos hyjë në kohën e seed-it të parë
    historite = {}
    me_e_mira = None  # (seed, individi)
    for seed in (0, 1, 2):
        fillimi = time.perf_counter()
        individi, historia, vleresime = genetic_algorithm(seed=seed)
        koha = time.perf_counter() - fillimi
        historite[seed] = historia
        h = historia["me_i_miri"]
        print(f"seed {seed}: M_min = {individi['fitness']:.6f}   "
              f"koha = {koha:.1f} s   vlerësime = {vleresime}   "
              f"më i miri në gjeneratën {h.index(h[-1])}")
        if me_e_mira is None or individi["fitness"] > me_e_mira[1]["fitness"]:
            me_e_mira = (seed, individi)

    seed, individi = me_e_mira
    x, rez = vlereso(individi["rendi"], individi["pikat"])
    rruga = RRENJA / "solutions" / "genetic_algorithm.json"
    with open(rruga, "w", encoding="utf-8") as f:
        json.dump({"metoda": "genetic_algorithm", "seed": seed, "M_min": rez[0],
                   "rezultati": rez, "rendi": individi["rendi"],
                   "pikat": individi["pikat"], "x": x}, f)

    # E lexojmë përsëri nga skedari dhe e kontrollojmë te ne dhe te ESA
    with open(rruga, encoding="utf-8") as f:
        x_lexuar = json.load(f)["x"]
    yni, esa = evaluate(x_lexuar), udp.fitness(x_lexuar)
    poshte, lart = udp.get_bounds()
    brenda = all(p <= v <= l for p, v, l in zip(poshte, x_lexuar, lart))
    assert yni == rez and is_valid(yni)
    assert is_valid(esa) and brenda and abs(yni[0] + esa[0]) <= 1e-4
    print(f"Më e mira: seed {seed}, {yni}")
    print(f"ESA: M_min = {-esa[0]:.6f}, e vlefshme: {is_valid(esa)}, "
          f"brenda kufijve: {brenda}")

    vizato(historite, RRENJA / "figures" / "11_genetic_algorithm.png")


if __name__ == "__main__":
    main()
