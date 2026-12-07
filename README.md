# Planifikimi i dërgesave të asteroideve (ESA SpOC)

Ky projekt zgjidh problemin e ESA-s për dërgimin e asteroideve te stacionet hapësinore, me 12 algoritme. Rezultati më i mirë është **M_min = 9.592**.

## 1. Problemi

Problemi vjen nga gara **ESA SpOC: Delivery Scheduling** (GECCO 2022):
https://optimize.esa.int/challenge/spoc-delivery-scheduling/About

**Të dhënat:**
- **340 asteroide** dhe **12 stacione**, gjatë **80 ditëve**.
- Çdo asteroid mund të mbërrijë te disa stacione, në kohë të ndryshme. Çdo mbërritje sjell tri materiale: **A, B dhe C**.

**Rregullat:**
- Çdo stacion ka **një dritare kohore**: periudhën kur pranon asteroide.
- Dritaret nuk mbivendosen. Mes dy dritareve duhet të ketë një pushim **më të madh se 1 ditë**.
- Një asteroid mund të dërgohet **te një stacion më së shumti**, dhe duhet të mbërrijë brenda dritares së atij stacioni.

**Qëllimi:** të bëjmë sa më të madhe **M_min**. Kjo është masa më e vogël që gjejmë kur shohim çdo stacion dhe çdo material. Pra, stacioni më i varfër, me materialin më të pakët, duhet të marrë sa më shumë.

## 2. Rezultati kryesor

**M_min = 9.592**, me **SA global + MILP + LNS**: Simulated Annealing global gjeti një rend të ri stacionesh, [2, 3, 9, 4, 10, 11, 7, 6, 1, 8, 12, 5], MILP caktoi asteroidet, dhe LNS e përmirësoi më tej.

Zgjidhja ndodhet te `solutions/sa_global.json`. E kontrolluam me kodin tonë dhe me kodin zyrtar të ESA-s (`src/esa_udp.py`): të dy japin 9.592187, dhe zgjidhja i plotëson të gjitha rregullat.

## 3. Algoritmet

| Algoritmi | Lloji | M_min | Skedari |
|---|---|---:|---|
| Shembulli i ESA-s (`udp.example()`) | pikë krahasimi | 0.000 | `src/esa_udp.py` |
| Random Search | heuristikë | 1.693 | `src/random_search.py` |
| Greedy | heuristikë | 5.151 | `src/greedy.py` |
| Simulated Annealing | metaheuristikë | 7.836 | `src/simulated_annealing.py` |
| Hill Climbing | heuristikë | 7.912 | `src/hill_climbing.py` |
| Genetic Algorithm | metaheuristikë | 8.140 | `src/genetic_algorithm.py` |
| MILP | metodë e saktë | 9.227 | `src/milp.py` |
| Hibrid SA + LP + MILP | hibrid | 9.398 | `src/hibrid.py` |
| Hibrid i përmirësuar | hibrid | 9.464 | `src/hibrid.py --profili c` |
| Iterated Local Search | hibrid | 9.520 | `src/ils.py` |
| MILP i përbashkët | metodë e saktë | 9.522 | `src/milp_i_perbashket.py` |
| LNS | hibrid | 9.524 | `src/lns.py` |
| SA global + MILP | hibrid | 9.563 | `src/sa_global.py` |
| **SA global + MILP + LNS** | hibrid | **9.592** | `src/sa_global.py` + `src/lns.py` |

Shënime:
- Shembulli i ESA-s i dërgon vetëm 12 asteroide, një për çdo stacion. Disa prej tyre nuk sjellin fare materialin C, prandaj M_min = 0.
- Hill Climbing e quajmë heuristikë, sepse ndalet te zgjidhja e parë e mirë që gjen dhe nuk kërkon më tej.
- LNS: MILP i përbashkët përsëritet rreth zgjidhjes më të mirë, me rreze të rastit 0.5–2 ditë.
- Ndryshimi i rendit të stacioneve ishte hapi vendimtar. Me rendin e vjetër kufiri teorik ishte rreth 9.547; me rendin e ri LP jep 9.61.
- Algoritmet nuk patën të njëjtën kohë. MILP dhe hibridet nisën nga dritaret që kishin gjetur algoritmet e mëparshme.

## 4. Ideja kryesore

Problemi ka **dy nivele**:

1. **Dritaret:** kur hapet dhe kur mbyllet çdo stacion.
2. **Caktimi:** cili asteroid shkon te cili stacion, kur dritaret janë vendosur.

**Hapi 1: metaheuristikat me Greedy ngecin rreth 8.** Simulated Annealing, Hill Climbing dhe Genetic Algorithm kërkojnë dritaret, por asteroidet i caktojnë me Greedy. Greedy është i shpejtë, por cakton keq. Prandaj këto metoda ndalen te 7.8–8.1.

**Hapi 2: MILP e përmirëson shumë caktimin.** MILP është model matematik, që gjen caktimin më të mirë për dritare të dhëna. Për **të njëjtat dritare**, MILP e rrit M_min **rreth 6–54%** krahasuar me Greedy. Kjo do të thotë që Greedy i gjykon gabim dritaret. Për shembull, sipas Greedy-t, dritaret e hibridit duken mesatare (7.64), por me MILP japin 9.46.

**Hapi 3: dritaret i vlerësojmë me LP dhe i caktojmë asteroidet me MILP.** MILP-ja e plotë është shumë e ngadaltë për ta përdorur me mijëra dritare. Prandaj përdorim **LP**, versionin e lehtë të MILP-së, që lejon edhe "copa" asteroidesh. LP zgjat pak dhe i vlerëson dritaret pothuajse njësoj si MILP. Kështu:
- Hibridi kërkon dritaret me Simulated Annealing dhe i vlerëson me LP.
- ILS i lëviz kufijtë e dritareve vetëm aty ku një mbërritje hyn ose del nga dritarja, sepse vetëm atje ndryshon LP.
- Në fund, për dritaret më të mira, MILP bën caktimin e saktë.
- MILP i përbashkët shkon një hap më tej: nis nga zgjidhja ILS dhe, për të njëjtin rend stacionesh, zgjedh me një model të vetëm edhe kufijtë e dritareve (±0.5 ditë), edhe asteroidet.
- LNS e përsërit MILP-në e përbashkët shumë herë: çdo herë nis nga zgjidhja më e mirë dhe i lë kufijtë të lëvizin 0.5, 1, 1.5 ose 2 ditë.
- Të gjitha këto e mbanin pothuajse të njëjtin rend stacionesh. SA global e ndryshon lirshëm edhe rendin: ndërron stacione, i zhvendos në vende të tjera dhe lëviz kufijtë. Gjeti rendin [2, 3, 9, 4, 10, 11, 7, 6, 1, 8, 12, 5], dhe LNS mbi këtë rend dha 9.592.

**Materiali C e kufizon rezultatin.** Mesatarisht, një mbërritje sjell 0.35 nga A, 0.28 nga B, por vetëm 0.23 nga C. Në 3506 nga 13 920 mbërritje, materiali C mungon fare. Te zgjidhja më e mirë, në 10 nga 12 stacionet, materiali më i pakët është C.

## 5. Figurat

**Krahasimi i algoritmeve.** M_min e zgjidhjes më të mirë të çdo algoritmi, me ngjyrë sipas llojit.

![Krahasimi](figures/13_krahasimi.png)

**Greedy kundrejt MILP.** Të njëjtat dritare, të caktuara një herë me Greedy dhe një herë me MILP. MILP fiton gjithmonë.

![Greedy kundrejt MILP](figures/14_greedy_vs_milp.png)

**Zgjidhja më e mirë (SA global + MILP + LNS), e vizatuar me kodin e ESA-s.** Sipër: sa material merr çdo stacion. Poshtë: dritaret e stacioneve dhe asteroidet që zgjodhëm.

![Zgjidhja më e mirë](figures/15_zgjidhja_me_e_mire.png)

## 6. Struktura e folderave

```
├── data/spoc/scheduling/candidates.txt   databaza e ESA-s
├── src/                                  algoritmet dhe vlerësuesi
│   ├── evaluate.py                       vlerësuesi ynë (me teste)
│   ├── esa_udp.py                        kodi zyrtar i ESA-s, i pandryshuar
│   ├── check_evaluate.py                 krahason vlerësuesin tonë me atë të ESA-s
│   └── random_search.py, greedy.py, ..., ils.py   algoritmet
├── solutions/                            zgjidhja më e mirë e çdo algoritmi (.json)
├── figures/                              grafikët
├── notebooks/
│   ├── 00_kaggle_fillestar.ipynb             puna fillestare në Kaggle
│   ├── 01_eda.ipynb                      analiza e databazës
│   └── 02_krahasimi.ipynb                krahasimi i algoritmeve
├── main.py                               shkarkon databazën dhe tregon disa numra
└── requirements.txt                      libraritë e nevojshme
```

Çdo zgjidhje te `solutions/` ka vektorin `x` me 1044 numra, në formatin që pranon ESA:
- 24 numrat e parë janë fillimi dhe mbarimi i dritares së çdo stacioni;
- pastaj, për secilin nga 340 asteroidet, vjen treshja [asteroid, stacion, mbërritje].

## 7. Si ekzekutohet

Të gjitha komandat ekzekutohen nga **dosja kryesore e projektit**, sepse kodi i ESA-s e kërkon databazën te `data/spoc/scheduling/`.

**Përgatitja** (Windows, PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python main.py                # shkarkon databazën, nëse mungon
```

**Shembuj komandash:**

```powershell
python src/evaluate.py        # testet e vlerësuesit
python src/check_evaluate.py  # vlerësuesi ynë kundrejt atij të ESA-s
python src/greedy.py          # Greedy, disa sekonda
python src/milp.py            # MILP mbi dritaret e dhëna
python src/ils.py --verifiko  # kontrollon zgjidhjen ILS (rreth 5 minuta)
python src/milp_i_perbashket.py --verifiko  # kontrollon zgjidhjen e MILP-së së përbashkët
python src/lns.py --verifiko  # kontrollon zgjidhjen LNS
python src/sa_global.py --verifiko  # kontrollon zgjidhjen më të mirë (disa sekonda)
```

Kërkime më të gjata:

```powershell
python src/hibrid.py --profili c --seeds 21 22 23
python src/ils.py --minuta 60 --seed 0
```

**Notebook-ët:**

```powershell
jupyter notebook notebooks/
```

Seksioni "Greedy kundrejt MILP" te `02_krahasimi.ipynb` zgjidh 5 MILP-e. Mund të zgjasë 15–30 minuta.
