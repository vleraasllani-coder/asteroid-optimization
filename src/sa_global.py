"""SA global: Simulated Annealing mbi rendin e stacioneve dhe kufijtë e dritareve.

Çfarë bën:
    Kërkon njëkohësisht rendin e 12 stacioneve dhe 11 kufijtë mes dritareve.
    Algoritmet e mëparshme (ILS, MILP i përbashkët, LNS) e mbanin pothuajse
    të njëjtin rend stacionesh. Ky algoritëm e ndryshon lirshëm rendin.

Si funksionon:
    1. Gjendja = (rendi i 12 stacioneve, 11 kufijtë). Kufiri k është fundi
       i dritares k; dritarja tjetër fillon 1.0001 ditë më vonë.
    2. Nota = LP-ja e caktimit, versioni i shpejtë i MILP-së.
    3. Nisja: rend i rastit, me kufij që i japin çdo dritareje afërsisht të
       njëjtin numër mbërritjesh.
    4. Lëvizjet:
       - 55%: një kufi kalon te momenti i një mbërritjeje të rastit mes dy
         kufijve fqinjë; në 70% të rasteve, vetëm brenda ±1.5 ditë;
       - 20%: ndërrohen dy stacione çfarëdo në rend;
       - 15%: një stacion zhvendoset në një vend tjetër në rend;
       - 10%: një grup kufijsh njëri pas tjetrit zhvendoset bashkë, me një
         sasi të rastit (normale, σ = 0.7 ditë).
       Lëvizja refuzohet nëse dy kufij fqinjë janë më afër se 1 ditë.
    5. Pranimi si te Simulated Annealing: lëvizja më e mirë pranohet gjithmonë;
       ajo më e keqe pranohet me gjasë exp(Δ / T). Temperatura T bie nga
       0.03 në 0.0005 gjatë kohës së dhënë.
    6. Në fund, për dritaret më të mira, MILP bën caktimin e saktë. Pastaj çdo
       dritare ngushtohet nga mbërritja e parë deri te e fundit.
    7. Rezultati ruhet te solutions/sa_global_milp.json (bashkë me rendin dhe
       kufijtë që gjeti SA). Ky është hapi i ndërmjetëm; hapi i fundit është
       LNS (src/lns.py), që e ruan zgjidhjen përfundimtare te sa_global.json.

Rezultati:
    Ekzekutimi i parë gjeti rendin [2, 3, 9, 4, 10, 11, 6, 7, 1, 8, 12, 5]
    (LP = 9.613, MILP = 9.5627; me LNS 9.584). Një ekzekutim tjetër gjeti
    rendin [2, 3, 9, 4, 10, 11, 7, 6, 1, 8, 12, 5] me LP = 9.6328. MILP-ja mbi
    këto dritare dha M_min = 9.575032 (solutions/sa_global_milp.json), dhe
    LNS e rriti në 9.592188, e vlefshme edhe te ESA (solutions/sa_global.json).
    Në një ekzekutim provë të rrugës më poshtë, src/lns.py arriti 9.591 për 20
    minuta dhe 9.592188 pas rreth 2 orësh. LNS përdor rastësi dhe kufij kohe,
    prandaj koha deri te rezultati ndryshon nga njëri ekzekutim te tjetri.

    Rruga e plotë:
        python src/sa_global.py --vetem-milp     # rendi + kufijtë e ruajtur -> MILP
        python src/lns.py --nisja solutions/sa_global_milp.json --dalja solutions/sa_global.json
        python src/sa_global.py --verifiko       # kontroll me ESA-n

Pse e përdorëm:
    Sepse rendi i stacioneve ishte hapi vendimtar. Me rendin e vjetër, edhe
    lëvizjet më të mira të kufijve nuk e kalonin dot rreth 9.55. Me rendin e
    ri, LP jep mbi 9.61.

Si ekzekutohet, nga rrënja e projektit (esa_udp.py e kërkon databazën te
./data/spoc/scheduling/candidates.txt):

    python src/sa_global.py --minuta 60 --seed 0   # kërkimi (plus deri 5 min MILP)
    python src/sa_global.py --vetem-milp           # pa SA: MILP mbi rendin dhe kufijtë e ruajtur
    python src/sa_global.py --verifiko             # kontrollon solutions/sa_global.json
"""
import argparse
import json
import math
import random
import time
from bisect import bisect_left, bisect_right
from pathlib import Path

from evaluate import DITE_MAX, N_STACIONE, build_x, evaluate, load_data
from hill_climbing import ndertoj_dritaret
from ils import (HENDEKU_ILS, kontrollo, mberritjet_sipas_stacionit,
                 vlera_lp, zgjidh_me_milp)
from milp_i_perbashket import ruaj, verifiko

RRENJA = Path(__file__).resolve().parent.parent
RRUGA = RRENJA / "solutions" / "sa_global.json"            # zgjidhja përfundimtare (pas LNS)
RRUGA_MILP = RRENJA / "solutions" / "sa_global_milp.json"  # SA global + MILP (hapi i ndërmjetëm)
T0, T1 = 0.03, 0.0005    # temperatura në fillim dhe në fund
AFERSIA_MIN = 1.0        # dy kufij fqinjë s'mund të jenë më afër se kaq ditë
RREZJA_AFER = 1.5        # lëvizjet "afër" e kufirit: brenda ±1.5 ditë
SIGMA_GRUPI = 0.7        # sa zhvendoset një grup kufijsh (devijimi standard)
SAKTESIA = 1e-6          # zhvendosje e vogël, që mbërritja të bjerë brenda dritares


def nisja_e_rastit(rng, kohet):
    """Rend i rastit + kufij me afërsisht të njëjtin numër mbërritjesh në çdo dritare."""
    rendi = list(range(1, N_STACIONE + 1))
    rng.shuffle(rendi)
    # Të gjitha mbërritjet bashkë; kufiri k vendoset te kuantili (k+1)/12
    te_gjitha = sorted(t for lista in kohet.values() for t in lista)
    n = len(te_gjitha)
    pikat = [te_gjitha[(k + 1) * n // N_STACIONE] for k in range(N_STACIONE - 1)]
    if not e_vlefshme(rendi, pikat):
        # Rrallë: kuantilet dalin shumë afër; atëherë i ndajmë 80 ditët njësoj
        pikat = [DITE_MAX * (k + 1) / N_STACIONE for k in range(N_STACIONE - 1)]
    return rendi, pikat


def e_vlefshme(rendi, pikat):
    """Kufijtë fqinjë të paktën 1 ditë larg dhe dritaret të vlefshme."""
    if any(b - a < AFERSIA_MIN for a, b in zip(pikat, pikat[1:])):
        return False
    return ndertoj_dritaret(rendi, pikat, HENDEKU_ILS) is not None


def leviz_kufirin(rendi, pikat, rng, kohet):
    """Një kufi kalon te momenti i një mbërritjeje të rastit mes fqinjëve."""
    k = rng.randrange(len(pikat))
    poshte = pikat[k - 1] if k > 0 else 0.0
    lart = pikat[k + 1] if k + 1 < len(pikat) else DITE_MAX
    if rng.random() < 0.7:  # 70%: vetëm afër vendit aktual
        poshte = max(poshte, pikat[k] - RREZJA_AFER)
        lart = min(lart, pikat[k] + RREZJA_AFER)

    # Kandidatët: kufiri vendoset aty ku një mbërritje e stacionit majtas
    # sapo hyn në dritare, ose aty ku një e stacionit djathtas sapo hyn në të vetën
    majtas, djathtas = kohet[rendi[k]], kohet[rendi[k + 1]]
    kandidatet = [t + SAKTESIA for t in
                  majtas[bisect_left(majtas, poshte):bisect_right(majtas, lart)]]
    kandidatet += [t - HENDEKU_ILS - SAKTESIA for t in
                   djathtas[bisect_left(djathtas, poshte + HENDEKU_ILS):
                            bisect_right(djathtas, lart + HENDEKU_ILS)]]
    if not kandidatet:
        return None
    pikat = list(pikat)
    pikat[k] = rng.choice(kandidatet)
    return list(rendi), pikat


def fqinji(rendi, pikat, rng, kohet):
    """Kthen një gjendje fqinje (rendi, pikat), ose None nëse lëvizja s'vlen."""
    r = rng.random()
    if r < 0.55:  # 55%: lëviz një kufi
        rezultati = leviz_kufirin(rendi, pikat, rng, kohet)
        if rezultati is None:
            return None
        rendi, pikat = rezultati
    elif r < 0.75:  # 20%: ndërro dy stacione çfarëdo
        rendi = list(rendi)
        i, j = rng.sample(range(N_STACIONE), 2)
        rendi[i], rendi[j] = rendi[j], rendi[i]
    elif r < 0.90:  # 15%: zhvendos një stacion në vend tjetër
        rendi = list(rendi)
        stacioni = rendi.pop(rng.randrange(N_STACIONE))
        rendi.insert(rng.randrange(N_STACIONE), stacioni)
    else:  # 10%: zhvendos bashkë një grup kufijsh njëri pas tjetrit
        i = rng.randrange(len(pikat))
        j = rng.randrange(i, len(pikat))
        zhvendosja = rng.gauss(0, SIGMA_GRUPI)
        pikat = [p + zhvendosja if i <= k <= j else p for k, p in enumerate(pikat)]
    return (rendi, pikat) if e_vlefshme(rendi, pikat) else None


def sa_global(minuta, seed):
    """Kërkimi. Kthen (LP, rendi, pikat) të gjendjes më të mirë."""
    rng = random.Random(seed)
    kohet = mberritjet_sipas_stacionit()
    rendi, pikat = nisja_e_rastit(rng, kohet)
    m = vlera_lp(rendi, pikat)
    me_e_mira = (m, rendi, pikat)
    print(f"Nisja: rendi = {rendi}, LP = {m:.4f}", flush=True)

    fillimi = time.monotonic()
    kohezgjatja = 60 * minuta
    iterimi, raporti_tjeter = 0, fillimi + 60
    while (koha := time.monotonic() - fillimi) < kohezgjatja:
        iterimi += 1
        # Temperatura bie gjeometrikisht nga T0 në T1
        T = T0 * (T1 / T0) ** (koha / kohezgjatja)
        gjendja = fqinji(rendi, pikat, rng, kohet)
        if gjendja is None:
            continue
        lp = vlera_lp(*gjendja)
        if lp is None:
            continue
        delta = lp - m
        if delta >= 0 or rng.random() < math.exp(delta / T):
            (rendi, pikat), m = gjendja, lp
            if m > me_e_mira[0]:
                me_e_mira = (m, rendi, pikat)
        if time.monotonic() >= raporti_tjeter:  # një raport në minutë
            raporti_tjeter += 60
            print(f"{koha / 60:.0f} min: iterime = {iterimi}, T = {T:.4f}, "
                  f"LP aktuale = {m:.4f}, më e mira = {me_e_mira[0]:.4f}, "
                  f"rendi = {me_e_mira[1]}", flush=True)
    return me_e_mira


def ngushto(dritaret, caktimet):
    """Çdo dritare bëhet [mbërritja e parë, mbërritja e fundit] e stacionit."""
    kohet = {}
    for a, (s, o) in caktimet.items():
        kohet.setdefault(s, []).append(load_data()[a][s][o - 1][0])
    return [[min(kohet[s]), max(kohet[s])] if s in kohet else dritaret[s - 1]
            for s in range(1, N_STACIONE + 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minuta", type=float, default=60,
                        help="sa minuta zgjat kërkimi (pa MILP-në e fundit)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verifiko", action="store_true",
                        help="pa kërkim: kontrollo solutions/sa_global.json")
    parser.add_argument("--vetem-milp", action="store_true",
                        help="pa SA: merr rendin dhe kufijtë nga sa_global_milp.json dhe bën vetëm MILP-në")
    args = parser.parse_args()

    load_data()
    if args.verifiko:
        return verifiko(RRUGA)

    if args.vetem_milp:
        with open(RRUGA_MILP, encoding="utf-8") as f:
            ruajtur = json.load(f)
        lp, rendi, pikat = ruajtur["kufiri_lp"], ruajtur["rendi"], ruajtur["pikat"]
        print(f"Rendi dhe kufijtë nga {RRUGA_MILP.name}: LP = {lp:.4f}, rendi = {rendi}")
    else:
        lp, rendi, pikat = sa_global(args.minuta, args.seed)
    print(f"\nMë e mira: LP = {lp:.4f}, rendi = {rendi}", flush=True)
    dritaret = ndertoj_dritaret(rendi, pikat, HENDEKU_ILS)
    rezultati = zgjidh_me_milp(dritaret)
    if rezultati is None:
        print("MILP s'gjeti zgjidhje brenda kohës")
        return
    _, rez, gap = rezultati

    # Caktimet nga MILP-ja; dritaret ngushtohen te mbërritjet e zgjedhura
    x_milp = rezultati[0]
    caktimet = {int(x_milp[i]): (int(x_milp[i + 1]), int(x_milp[i + 2]))
                for i in range(len(dritaret) * 2, len(x_milp), 3)
                if x_milp[i + 1] != 0}
    x = build_x(ngushto(dritaret, caktimet), caktimet)
    rez = evaluate(x)
    print(f"MILP: M_min = {rez[0]:.6f}   gap = {gap:.3%}")

    # Ruhet vetëm nëse kalon kontrollin dhe e kalon zgjidhjen e ruajtur
    rekordi = None
    if RRUGA_MILP.exists() and not args.vetem_milp:
        with open(RRUGA_MILP, encoding="utf-8") as f:
            rekordi = evaluate(json.load(f)["x"])[0]
    if not kontrollo(x, rez):
        print("Nuk u ruajt: kontrolli dështoi")
    elif rekordi is not None and rez[0] <= rekordi:
        print(f"Nuk u ruajt: {rez[0]:.6f} nuk e kalon {rekordi:.6f}")
    else:
        ruaj({"metoda": "SA global + MILP", "seed": args.seed, "minuta": args.minuta,
              "kufiri_lp": lp, "M_min": rez[0], "gap": gap, "rezultati": rez,
              "rendi": rendi, "pikat": pikat, "x": x}, RRUGA_MILP)
        print("Hapi tjetër: python src/lns.py --nisja solutions/sa_global_milp.json "
              "--dalja solutions/sa_global.json")


if __name__ == "__main__":
    main()
