![Asteroid delivery to space stations](figures/banner.jpg)

# Asteroid Delivery Scheduling (ESA SpOC)

This project solves ESA's problem of delivering asteroids to space stations, using 12 algorithms. The best result is **M_min = 9.592**.

**Project report** (in Albanian, Word): [`docs/DAA-raporti.docx`](docs/DAA-raporti.docx)

## 1. The problem

The problem comes from the **ESA SpOC: Delivery Scheduling** competition (GECCO 2022):
https://optimize.esa.int/challenge/spoc-delivery-scheduling/About

**Data:**
- **340 asteroids** and **12 stations**, over **80 days**.
- Each asteroid can reach several stations, at different times. Each arrival brings three materials: **A, B and C**.

**Rules:**
- Each station has **one time window**: the period in which it accepts asteroids.
- Windows do not overlap. Between two windows there must be a gap of **at least 1 day**.
- An asteroid can be delivered **to at most one station**, and it must arrive inside that station's window.

**Goal:** make **M_min** as large as possible. This is the smallest amount we find when we look at every station and every material. In other words, the poorest station, in its scarcest material, should receive as much as possible.

### Rules, illustrated

![Rules of the problem](figures/17_rregullat.png)

1. **Time windows:** the 12 windows of our best solution on the 80-day timeline. They never overlap, and between two windows there is always a gap of at least 1 day (in our solution the smallest gap is 1.011 days). The small lines underneath are the arrivals of the asteroids we chose.
2. **Assignment:** an asteroid can arrive at several stations at different times. We pick at most one of these arrivals, and it must fall inside that station's window.
3. **Goal:** the total amount of materials A, B and C that each station receives. M_min is the lowest bar (station S6, material B, 9.592); we want to raise it as high as possible. The y-axis starts at 9 so the differences are visible.

## 2. Problems

The challenge has one problem, as listed on ESA's [Problems](https://optimize.esa.int/challenge/spoc-delivery-scheduling/Problems) page:

| Problem | Objectives | Dimension | Our best M_min |
|---|:---:|:---:|:---:|
| Delivery Scheduling | 1 | 1044 | **9.592** |

- **1 objective:** maximise M_min (ESA's code returns −M_min, because it minimises).
- **1044 decision variables:** 24 numbers for the 12 windows (start, end) + 340 × 3 numbers for the asteroids (asteroid, station, arrival).

## 3. Dependencies

ESA's evaluation code, as listed on the [Dependencies](https://optimize.esa.int/challenge/spoc-delivery-scheduling/Dependencies) page, was written and tested in **Python 3.8** and depends on:

- `matplotlib >= 3.4.3`
- `numpy >= 1.12.0`

Our algorithms also need (all in `requirements.txt`):

| Library | Used for |
|---|---|
| `numpy` | arrays and computations |
| `scipy` | LP and MILP models |
| `highspy` | HiGHS solver for LP/MILP (joint MILP, LNS, LNS with blocks) |
| `pytest` | automatic tests (`tests/`) |
| `matplotlib` | figures and ESA's `udp.plot` |
| `pandas` | tables in the notebooks |
| `requests` | downloading the dataset (`main.py`) |
| `jupyter` | running the notebooks |

## 4. Main result

**M_min = 9.592**, with **global SA + MILP + LNS**: global Simulated Annealing found a new order of the stations, [2, 3, 9, 4, 10, 11, 7, 6, 1, 8, 12, 5], MILP assigned the asteroids, and LNS improved the solution further.

The solution is in `solutions/sa_global.json`. We checked it with our own code and with ESA's official code (`src/esa_udp.py`): both give 9.592187, and the solution satisfies all the rules.

## 5. Algorithms

| Algorithm | Type | M_min | File |
|---|---|---:|---|
| ESA example (`udp.example()`) | baseline | 0.000 | `src/esa_udp.py` |
| Random Search | heuristic | 1.693 | `src/random_search.py` |
| Greedy | heuristic | 5.151 | `src/greedy.py` |
| Simulated Annealing | metaheuristic | 7.836 | `src/simulated_annealing.py` |
| Hill Climbing | heuristic | 7.912 | `src/hill_climbing.py` |
| Genetic Algorithm | metaheuristic | 8.140 | `src/genetic_algorithm.py` |
| MILP | exact method | 9.227 | `src/milp.py` |
| Hybrid SA + LP + MILP | hybrid | 9.398 | `src/hibrid.py` |
| Improved hybrid | hybrid | 9.464 | `src/hibrid.py --profili c` |
| Iterated Local Search | hybrid | 9.520 | `src/ils.py` |
| Joint MILP | exact method | 9.522 | `src/milp_i_perbashket.py` |
| LNS | hybrid | 9.524 | `src/lns.py` |
| Global SA + MILP | hybrid | 9.575 | `src/sa_global.py` → `solutions/sa_global_milp.json` |
| **Global SA + MILP + LNS** | hybrid | **9.592** | `src/sa_global.py` + `src/lns.py` → `solutions/sa_global.json` |

Notes:
- **Why 12 algorithms but 13 results:** the 12 algorithms are the 12 programs in `src/` (Random Search, Greedy, Simulated Annealing, Hill Climbing, Genetic Algorithm, MILP, Hybrid, ILS, Joint MILP, LNS, Global SA, LNS with blocks). The table has 13 results because the improved hybrid is another profile of the same hybrid program (`--profili c`), and the last two rows are global SA before and after LNS. ESA's example is not our algorithm, only a baseline. LNS with blocks (`src/lns_blloqe.py`) has no row of its own, because it found no further improvement (see below).
- ESA's example delivers only 12 asteroids, one per station. Some of them bring no material C at all, so M_min = 0.
- We call Hill Climbing a heuristic because it stops at the first good solution it finds and does not search further.
- LNS: the joint MILP is repeated around the best solution, with a random radius of 0.5–2 days.
- A first global SA run found the order [2, 3, 9, 4, 10, 11, 6, 7, 1, 8, 12, 5] (MILP 9.563, with LNS 9.584). A second run swapped stations 6 and 7 and gave the final result.
- `src/lns_blloqe.py` (LNS that rebuilds blocks of up to 10 stations with an exact MILP) found no further improvement of the final solution, and a MILP over all 12 stations proves that, for this station order, M_min cannot exceed 9.600.
- Changing the order of the stations was the decisive step. With the old order the theoretical bound was about 9.547; with the new order the LP gives 9.63.
- The algorithms did not get the same amount of time. MILP and the hybrids started from the windows found by the earlier algorithms.

## 6. Main idea

The problem has **two levels**:

1. **Windows:** when each station opens and closes.
2. **Assignment:** which asteroid goes to which station, once the windows are fixed.

**Step 1: metaheuristics with Greedy get stuck around 8.** Simulated Annealing, Hill Climbing and the Genetic Algorithm search for the windows, but assign the asteroids with Greedy. Greedy is fast but assigns poorly. That is why these methods stop at 7.8–8.1.

**Step 2: MILP greatly improves the assignment.** MILP is a mathematical model that finds the best assignment for given windows. For **the same windows**, MILP increases M_min by **about 6–54%** compared with Greedy. This means that Greedy judges the windows wrongly. For example, according to Greedy the hybrid's windows look average (7.64), but with MILP they give 9.46.

**Step 3: we evaluate windows with LP and assign asteroids with MILP.** The full MILP is too slow to use on thousands of windows. So we use **LP**, the relaxed version of MILP, which also allows "fractions" of asteroids. LP is fast and rates the windows almost the same way as MILP. Therefore:
- The hybrid searches for windows with Simulated Annealing and evaluates them with LP.
- ILS moves the window boundaries only where an arrival enters or leaves a window, because only there does the LP value change.
- At the end, for the best windows, MILP makes the exact assignment.
- The joint MILP goes one step further: it starts from the ILS solution and, for the same station order, chooses in a single model both the window boundaries (±0.5 days) and the asteroids.
- LNS repeats the joint MILP many times: each time it starts from the best solution and lets the boundaries move by 0.5, 1, 1.5 or 2 days.
- All of these kept almost the same station order. Global SA also changes the order freely: it swaps stations, moves them to other positions and shifts the boundaries. It found the order [2, 3, 9, 4, 10, 11, 7, 6, 1, 8, 12, 5], and LNS on this order gave 9.592.

**Material C limits the result.** On average, an arrival brings 0.35 of A, 0.28 of B, but only 0.23 of C. In 3,506 of the 13,920 arrivals, material C is missing entirely. In the best solution, the scarcest material is C in 10 of the 12 stations.

## 7. Figures

**Comparison of the algorithms.** M_min of the best solution of each algorithm, coloured by type.

![Comparison](figures/13_krahasimi.png)

**Greedy vs MILP.** The same windows, assigned once with Greedy and once with MILP. MILP always wins.

![Greedy vs MILP](figures/14_greedy_vs_milp.png)

**The best solution (global SA + MILP + LNS), drawn with ESA's code.** Top: how much material each station receives. Bottom: the station windows and the asteroids we selected.

![Best solution](figures/15_zgjidhja_me_e_mire.png)

## 8. Folder structure

```
├── data/spoc/scheduling/candidates.txt   ESA's dataset
├── src/                                  algorithms and evaluator
│   ├── evaluate.py                       our evaluator (with tests)
│   ├── esa_udp.py                        ESA's official code, unchanged
│   ├── check_evaluate.py                 compares our evaluator with ESA's on all saved solutions
│   └── random_search.py, greedy.py, ..., lns_blloqe.py   the algorithms
├── tests/                                automatic tests (pytest)
├── solutions/                            best solution of each algorithm (.json)
│   ├── sa_global_milp.json               intermediate step: global SA + MILP (9.575)
│   └── sa_global.json                    final solution (9.592)
├── figures/                              plots
├── docs/DAA-raporti.docx                 project report (Word, in Albanian)
├── notebooks/
│   ├── 01_eda.ipynb                      dataset analysis
│   ├── 02_krahasimi.ipynb                comparison of the algorithms
│   ├── 03_kaggle_full_project.ipynb      the whole project in one notebook (runs on Kaggle)
│   └── 04_algoritmet.ipynb               runs all 12 algorithms step by step with the project code (about 30 min)
├── main.py                               downloads the dataset and prints some numbers
├── requirements.txt                      required libraries (minimum versions)
├── requirements-lock.txt                 exact tested versions
├── .github/workflows/tests.yml           runs the tests automatically on GitHub
└── LICENSE                               MIT licence
```

Every solution in `solutions/` contains the vector `x` with 1044 numbers, in the format ESA accepts:
- the first 24 numbers are the start and end of each station's window;
- then, for each of the 340 asteroids, comes the triple [asteroid, station, arrival].

## 9. How to run

All commands are run from the **project's root folder**, because ESA's code looks for the dataset in `data/spoc/scheduling/`.

**Setup** (Windows, PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements-lock.txt   # exact tested versions (or requirements.txt for minimum versions)
python main.py                # downloads the dataset if it is missing
```

**Example commands:**

```powershell
python -m pytest tests        # all automatic tests (evaluator + every saved solution vs ESA)
python src/evaluate.py        # evaluator tests
python src/check_evaluate.py  # our evaluator vs ESA's, on 200 random and all saved solutions
python src/greedy.py          # Greedy, a few seconds
python src/milp.py            # MILP on the given windows
python src/ils.py --verifiko  # checks the ILS solution (about 5 minutes)
python src/milp_i_perbashket.py --verifiko  # checks the joint MILP solution
python src/lns.py --verifiko  # checks the LNS solution
python src/sa_global.py --verifiko  # checks the best solution (a few seconds)
```

**Reproducing the best result (9.592):**

These are the exact commands of the test run that reproduced the saved solution:

```powershell
# 1. MILP on the station order and cuts found by global SA (saved in solutions/sa_global_milp.json) -> 9.575
python src/sa_global.py --vetem-milp
# 2. LNS from that solution: 9.591 after 20 minutes (seed 1) ...
python src/lns.py --nisja solutions/sa_global_milp.json --dalja solutions/sa_global.json --minuta 10 --hapa 30 --seed 1
# ... then continued with seed 2 (it starts from the better of the two files) -> 9.592188 after about 2 hours in total
python src/lns.py --nisja solutions/sa_global_milp.json --dalja solutions/sa_global.json --minuta 10 --hapa 12 --seed 2
# 3. Check the final solution with ESA's code
python src/sa_global.py --verifiko
```

The order and cuts in step 1 were found by a long global SA run. To search for them again from scratch (hours): `python src/sa_global.py --minuta 60 --seed 0`; it saves its result in `solutions/sa_global_milp.json`.

The MILP and LNS steps have time limits and use randomness, so on another computer the numbers and the time needed can differ slightly (step 1 gave 9.575 in our run and 9.565 in another). The best solution found is always kept in `solutions/sa_global.json`.

Longer searches:

```powershell
python src/hibrid.py --profili c --seeds 21 22 23
python src/ils.py --minuta 60 --seed 0
```

**Notebooks:**

```powershell
jupyter notebook notebooks/
```

**Kaggle:** `notebooks/03_kaggle_full_project.ipynb` contains the whole project in one self-contained notebook. It downloads the dataset and ESA's code by itself, runs the baselines and a short global SA demo, and verifies the best solution (9.592) with ESA's code. On Kaggle: *Create → New Notebook → File → Import Notebook*, then turn on *Settings → Internet*. It runs in about 7–10 minutes.

The "Greedy vs MILP" section of `02_krahasimi.ipynb` solves 5 MILPs. It can take 15–30 minutes.
