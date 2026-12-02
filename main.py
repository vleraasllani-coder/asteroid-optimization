import json
import os

import requests

# Linku i databazes
URL = "https://api.optimize.esa.int/data/spoc/scheduling/candidates.txt"

# Rruga lokale e databazes (sipas CLAUDE.md)
RRUGA = os.path.join("data", "spoc", "scheduling", "candidates.txt")

# Shkarkimi i databazes vetem nese skedari nuk ekziston
if os.path.exists(RRUGA):
    print("Databaza ekziston tashme:", RRUGA)
else:
    # Krijimi i folderave data/spoc/scheduling
    os.makedirs(os.path.dirname(RRUGA), exist_ok=True)

    response = requests.get(URL, timeout=60)
    response.raise_for_status()

    # Ruajtja e databazes
    with open(RRUGA, "w", encoding="utf-8") as file:
        file.write(response.text)

    print("Databaza u shkarkua me sukses!")

# Leximi i databazes nga skedari (eshte ne formatin JSON)
with open(RRUGA, "r", encoding="utf-8") as file:
    data = json.load(file)

print("Madhësia e skedarit:", os.path.getsize(RRUGA), "bajt")

# Numri i asteroideve
print("Numri i asteroideve:", len(data))

# Numri i stacioneve per asteroidin e pare
print("Stacionet per asteroidin e pare:", len(data["1"]))

# Numerimi i mundesive te transferimit
total = 0

for asteroid in data.values():
    for station in asteroid.values():
        total += len(station)

print("Numri total i mundesive te transferimit:", total)

# Analiza e mundesive per asteroid
print("\nMundesite per 5 asteroidet e pare:")

for asteroid_id, stations in list(data.items())[:5]:
    total_mundesi = 0

    for trips in stations.values():
        total_mundesi += len(trips)

    print("Asteroidi", asteroid_id, "ka", total_mundesi, "mundesi transferimi")

# Shembull: mundesite per asteroidin 1, stacionin 9
# Cdo mundesi eshte [T_arr, mA, mB, mC]
print("\nMundësitë e transferimit për asteroidin 1, stacionin 9:")
print(data["1"]["9"])
