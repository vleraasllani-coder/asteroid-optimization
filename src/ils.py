"""Iterated Local Search (ILS): kërkim lokal i saktë, i përsëritur pas çdo "shkundjeje".

Çfarë bën:
    Përmirëson dritaret e zgjidhjes sonë më të mirë. Kërkon me kujdes përreth
    derisa nuk gjen më përmirësim, pastaj e shkund pak zgjidhjen dhe kërkon
    sërish.

Si funksionon:
    1. Nis nga dritaret e solutions/hibrid_permiresuar.json (9.464).
    2. Kërkimi lokal: për çdo kufi mes dy dritareve, provon vetëm vendet ku
       një mbërritje hyn ose del nga dritarja. Mban vendin më të mirë sipas
       LP-së, versionit të shpejtë të MILP-së. Pastaj provon t'u ndërrojë
       radhën dy stacioneve fqinjë. E përsërit derisa s'ka më përmirësim.
    3. Shkundja: zhvendos rastësisht 2-4 kufij dhe ndonjëherë ndërron dy
       stacione fqinjë. Pastaj bën sërish kërkimin lokal.
    4. Mban gjithmonë dritaret më të mira që ka gjetur.
    5. Në fund, i zgjidh dritaret më të mira me MILP-në e plotë.

Rezultati:
    Dritaret DRITARET_ILS japin LP = 9.574. Një provë MILP me 60 sekonda dha
    M_min = 9.514, e vlefshme edhe te ESA. Me --verifiko, MILP ka 300 sekonda
    dhe rezultati ruhet te solutions/ils.json.

Pse e përdorëm:
    Sepse LP ndryshon vetëm kur një mbërritje hyn ose del nga një dritare,
    ndaj mjafton të provojmë vetëm ato vende, në vend të hapave të rastit.

Si ekzekutohet, nga rrënja e projektit (esa_udp.py e kërkon databazën te
./data/spoc/scheduling/candidates.txt):

    python src/ils.py --minuta 60 --seed 0    # kërkimi
    python src/ils.py --verifiko              # vetëm kontrolli i DRITARET_ILS
"""
import argparse
import json
import random
import time
from pathlib import Path

from evaluate import N_KOHE, N_STACIONE, build_x, evaluate, is_valid, load_data
from hill_climbing import ndertoj_dritaret
from milp import MAX_MUNDESI, milp_assignment

RRENJA = Path(__file__).resolve().parent.parent
HENDEKU_ILS = 1.0001   # pushimi mes dritareve: ESA kërkon të paktën 1 ditë; 0.0001 për siguri numerike
RREZJA = 4.0           # sa ditë larg kufirit aktual provohen vendet e reja
N_TE_MIRA = 3          # sa grupe dritaresh i jepen MILP-së në fund
KOHA_MILP = 300        # sekonda për çdo MILP
SAKTESIA = 1e-9        # përmirësim më i vogël se ky nuk llogaritet

# Këto dritare u gjetën nga ky algoritëm, me disa ekzekutime të gjata të
# nisura nga zgjidhja 9.464 (solutions/hibrid_permiresuar.json).
# {stacioni: [fillimi, fundi]}
DRITARET_ILS = {
    1: [62.210101, 65.291001], 2: [47.957101, 51.703001],
    3: [38.265101, 42.506001], 4: [0.0, 21.323001],
    5: [22.323101, 29.448001], 6: [74.206101, 80.0],
    7: [56.600101, 61.210001], 8: [66.291101, 69.581001],
    9: [52.703101, 55.600001], 10: [30.448101, 37.265001],
    11: [43.506101, 46.957001], 12: [70.581101, 73.206001],
}


def vlera_lp(rendi, pikat):
    """Kthen LP-në e dritareve, ose None nëse dritaret nuk janë të vlefshme."""
    dritaret = ndertoj_dritaret(rendi, pikat, HENDEKU_ILS)
    if dritaret is None:
        return None
    return milp_assignment(dritaret, relaksim=True)[0]


def mberritjet_sipas_stacionit():
    """Kthen {stacioni: [kohët e mbërritjeve]}, vetëm ato që MILP i lejon."""
    kohet = {s: set() for s in range(1, N_STACIONE + 1)}
    for stacionet in load_data().values():
        for s, lista in stacionet.items():
            for o, mundesia in enumerate(lista, start=1):
                if o <= MAX_MUNDESI:
                    kohet[s].add(mundesia[0])
    return {s: sorted(t) for s, t in kohet.items()}


def vendet_kandidate(pika, stacioni_majtas, stacioni_djathtas, kohet):
    """Vendet ku ia vlen të provohet kufiri mes dy dritareve fqinje.

    Kufiri "pika" është fundi i dritares majtas. Dritarja djathtas fillon te
    pika + HENDEKU_ILS. Një mbërritje t:
      - hyn në dritaren majtas kur pika >= t,
      - hyn në dritaren djathtas kur pika <= t - HENDEKU_ILS.
    Midis dy vendeve të tilla njëra pas tjetrës, LP nuk ndryshon. Prandaj
    provojmë vetëm një vend në mes të çdo hapësire.
    """
    poshte, lart = pika - RREZJA, pika + RREZJA
    kufijte = {t for t in kohet[stacioni_majtas] if poshte <= t <= lart}
    kufijte |= {t - HENDEKU_ILS for t in kohet[stacioni_djathtas]
                if poshte <= t - HENDEKU_ILS <= lart}
    kufijte = sorted(kufijte | {poshte, lart})
    return [(a + b) / 2 for a, b in zip(kufijte, kufijte[1:])]


def kerkim_lokal(rendi, pikat, m, kohet, afati):
    """Përmirëson (rendi, pikat) derisa s'ka më përmirësim ose mbaron koha.

    Kthen (rendi, pikat, LP).
    """
    rendi, pikat = list(rendi), list(pikat)
    u_permiresua = True
    while u_permiresua and time.monotonic() < afati:
        u_permiresua = False

        # a) Çdo kufi mes dy dritareve: mban vendin më të mirë
        for i in range(len(pikat)):
            vendet = vendet_kandidate(pikat[i], rendi[i], rendi[i + 1], kohet)
            for vendi in vendet:
                if time.monotonic() >= afati:
                    return rendi, pikat, m
                prova = pikat[:i] + [vendi] + pikat[i + 1:]
                lp = vlera_lp(rendi, prova)
                if lp is not None and lp > m + SAKTESIA:
                    pikat, m, u_permiresua = prova, lp, True

        # b) Ndërrimi i radhës së dy stacioneve fqinjë
        for i in range(N_STACIONE - 1):
            if time.monotonic() >= afati:
                return rendi, pikat, m
            prova = list(rendi)
            prova[i], prova[i + 1] = prova[i + 1], prova[i]
            lp = vlera_lp(prova, pikat)
            if lp is not None and lp > m + SAKTESIA:
                rendi, m, u_permiresua = prova, lp, True
    return rendi, pikat, m


def shkund(rendi, pikat, rng):
    """Ndryshim i rastit, më i madh se ato të kërkimit lokal.

    Zhvendos 2-4 kufij me një vlerë të rastit rreth 0 (zakonisht nën 1 ditë),
    dhe me 30% gjasë ndërron dy stacione fqinjë.
    Provon deri sa të dalin dritare të vlefshme.
    """
    while True:
        rendi_ri, pikat_reja = list(rendi), list(pikat)
        for i in rng.sample(range(len(pikat)), rng.randint(2, 4)):
            pikat_reja[i] += rng.gauss(0, 1)
        if rng.random() < 0.3:
            i = rng.randrange(N_STACIONE - 1)
            rendi_ri[i], rendi_ri[i + 1] = rendi_ri[i + 1], rendi_ri[i]
        if ndertoj_dritaret(rendi_ri, pikat_reja, HENDEKU_ILS) is not None:
            return rendi_ri, pikat_reja


def lexo_nisjen():
    """Kthen (rendi, pikat) nga solutions/hibrid_permiresuar.json."""
    with open(RRENJA / "solutions" / "hibrid_permiresuar.json",
              encoding="utf-8") as f:
        x = json.load(f)["x"]
    dritaret = [x[i:i + 2] for i in range(0, N_KOHE, 2)]
    rendi = sorted(range(1, N_STACIONE + 1), key=lambda s: dritaret[s - 1][0])
    # Pikat janë mbarimet e 11 dritareve të para
    return rendi, [dritaret[s - 1][1] for s in rendi[:-1]]


def ils(minuta, seed):
    """Kthen listën e dritareve më të mira: [(LP, rendi, pikat), ...]."""
    rng = random.Random(seed)
    kohet = mberritjet_sipas_stacionit()
    fillimi = time.monotonic()
    afati = fillimi + 60 * minuta

    rendi, pikat = lexo_nisjen()
    m = vlera_lp(rendi, pikat)
    print(f"Nisja: LP = {m:.4f}", flush=True)
    rendi, pikat, m = kerkim_lokal(rendi, pikat, m, kohet, afati)
    # {LP e rrumbullakosur: (LP, rendi, pikat)}; çelësi heq dyfishimet
    te_mirat = {round(m, 6): (m, rendi, pikat)}
    print(f"Pas kërkimit të parë lokal: LP = {m:.4f}", flush=True)

    raundi = 0
    while time.monotonic() < afati:
        raundi += 1
        rendi_ri, pikat_reja = shkund(rendi, pikat, rng)
        lp = vlera_lp(rendi_ri, pikat_reja)
        rendi_ri, pikat_reja, lp = kerkim_lokal(rendi_ri, pikat_reja, lp,
                                                kohet, afati)
        te_mirat.setdefault(round(lp, 6), (lp, rendi_ri, pikat_reja))
        if len(te_mirat) > N_TE_MIRA:
            del te_mirat[min(te_mirat)]
        # Pranohet nëse nuk doli më keq; përndryshe kthehemi te e mëparshmja
        if lp >= m:
            rendi, pikat, m = rendi_ri, pikat_reja, lp
        me_e_mira = max(te_mirat)
        print(f"Raundi {raundi}: LP = {lp:.4f}, aktuale = {m:.4f}, "
              f"më e mira = {me_e_mira:.4f}, "
              f"koha = {(time.monotonic() - fillimi) / 60:.1f} min", flush=True)
    return sorted(te_mirat.values(), key=lambda v: v[0], reverse=True)


def zgjidh_me_milp(dritaret):
    """MILP e plotë; kthen (x, rezultati, gap) ose None."""
    m, caktimet, gap = milp_assignment(dritaret, time_limit=KOHA_MILP)
    if m is None:
        return None
    x = build_x(dritaret, caktimet)
    return x, evaluate(x), gap


def kontrollo(x, rez):
    """True nëse zgjidhja është e vlefshme te ne, te ESA dhe brenda kufijve."""
    # Importohet këtu, sepse e lexon databazën menjëherë kur importohet
    from esa_udp import udp

    esa = udp.fitness(x)
    lb, ub = udp.get_bounds()
    brenda = all(p <= v <= l for p, v, l in zip(lb, x, ub))
    print(f"Ne:  {rez}")
    print(f"ESA: M_min = {-esa[0]:.6f}, e vlefshme: {is_valid(esa)}, "
          f"brenda kufijve: {brenda}")
    return (is_valid(rez) and is_valid(esa) and brenda
            and abs(rez[0] + esa[0]) <= 1e-4)


def ruaj(zgjidhja):
    rruga = RRENJA / "solutions" / "ils.json"
    with open(rruga, "w", encoding="utf-8") as f:
        json.dump(zgjidhja, f)
    # E lexojmë përsëri nga skedari, për t'u siguruar që u ruajt saktë
    with open(rruga, encoding="utf-8") as f:
        assert evaluate(json.load(f)["x"]) == zgjidhja["rezultati"]
    print(f"U ruajt te {rruga.relative_to(RRENJA)}")


def verifiko():
    """Pa kërkim: MILP mbi DRITARET_ILS dhe kontroll me ESA-n; skedari s'ndryshon."""
    dritaret = [DRITARET_ILS[s] for s in range(1, N_STACIONE + 1)]
    print(f"LP = {milp_assignment(dritaret, relaksim=True)[0]:.6f}", flush=True)
    print(f"MILP, deri në {KOHA_MILP} s...", flush=True)
    rezultati = zgjidh_me_milp(dritaret)
    if rezultati is None:
        print("MILP s'gjeti zgjidhje brenda kohës")
        return
    x, rez, gap = rezultati
    print(f"M_min = {rez[0]:.6f}   gap = {gap:.3%}")
    # Verifikimi s'e ndryshon skedarin: MILP-ja ka kufi kohe, prandaj një
    # ekzekutim i ri mund të japë rezultat pak më ndryshe nga ai i ruajturi
    with open(RRENJA / "solutions" / "ils.json", encoding="utf-8") as f:
        x_ruajtur = json.load(f)["x"]
    print(f"\nZgjidhja e ruajtur te solutions/ils.json:")
    kontrollo(x_ruajtur, evaluate(x_ruajtur))
    print(f"MILP i ri: {rez[0]:.6f}, kontrolli: {'Po' if kontrollo(x, rez) else 'Jo'} "
          "(nuk ruhet; për kërkim të ri përdor --minuta)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minuta", type=float, default=60,
                        help="sa minuta zgjat kërkimi (pa MILP-në e fundit)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verifiko", action="store_true",
                        help="pa kërkim: MILP mbi DRITARET_ILS dhe kontroll me ESA-n")
    args = parser.parse_args()

    load_data()
    if args.verifiko:
        return verifiko()

    te_mirat = ils(args.minuta, args.seed)
    me_e_mira = None
    for lp, rendi, pikat in te_mirat:
        dritaret = ndertoj_dritaret(rendi, pikat, HENDEKU_ILS)
        rezultati = zgjidh_me_milp(dritaret)
        if rezultati is None:
            print(f"LP = {lp:.4f}: MILP s'gjeti zgjidhje", flush=True)
            continue
        x, rez, gap = rezultati
        print(f"LP = {lp:.4f}   MILP = {rez[0]:.6f}   gap = {gap:.3%}",
              flush=True)
        if is_valid(rez) and (me_e_mira is None or rez[0] > me_e_mira["M_min"]):
            me_e_mira = {"metoda": "ils", "seed": args.seed,
                         "minuta": args.minuta, "M_min": rez[0],
                         "kufiri_lp": lp, "gap": gap, "rezultati": rez,
                         "rendi": rendi, "pikat": pikat, "x": x,
                         "dritaret": {s: dritaret[s - 1]
                                      for s in range(1, N_STACIONE + 1)}}
    if me_e_mira is None:
        print("Nuk u gjet zgjidhje e vlefshme")
        return

    print(f"\nDritaret më të mira (për t'i kopjuar te DRITARET_ILS):")
    print({s: [round(t, 6) for t in d]
           for s, d in me_e_mira["dritaret"].items()})

    # Ruhet vetëm nëse kalon kontrollin dhe zgjidhjen e ruajtur te ils.json
    rruga = RRENJA / "solutions" / "ils.json"
    rekordi = None
    if rruga.exists():
        with open(rruga, encoding="utf-8") as f:
            rekordi = json.load(f)["M_min"]
    if not kontrollo(me_e_mira["x"], me_e_mira["rezultati"]):
        print("Nuk u ruajt: kontrolli dështoi")
    elif rekordi is not None and me_e_mira["M_min"] <= rekordi:
        print(f"Nuk u ruajt: {me_e_mira['M_min']:.6f} nuk e kalon {rekordi:.6f}")
    else:
        ruaj(me_e_mira)


if __name__ == "__main__":
    main()
