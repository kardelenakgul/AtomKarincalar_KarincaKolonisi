"""Derste yazılan genetik algoritma (hocanın kodu) — deney altyapısına bağlanmış hâli.

Fonksiyonlar (random_tour, tournament, order_crossover, inversion, tour_length, ga) dersteki
koddan AYNEN alınmıştır. Tek fark: `ga` içine isteğe bağlı `time_limit` (saniye) eklendi ve
geçmiş, nesil başına (geçen_süre, en_iyi_uzunluk) olarak tutuluyor. Böylece GA'ya, ACO ile
aynı süre verilebiliyor (yönerge: karşılaştırılan yöntemlere yaklaşık aynı süre).
`generations` verilirse süre limiti olmadan dersteki gibi çalışır.
"""
import random
import time

import numpy as np


def tour_length(tour, D):
    total = 0
    for i in range(len(tour) - 1):    # ardışık şehirler arasındaki mesafeler
        city = tour[i]
        next_city = tour[i + 1]
        total = total + D[city][next_city]
    last_city = tour[-1]
    first_city = tour[0]
    total = total + D[last_city][first_city]   # son şehirden başa dönüş
    return total


def random_tour(n, rng):
    tour = list(range(n))
    rng.shuffle(tour)
    return tour


def tournament(population, lengths, k, rng):
    candidates = rng.sample(range(len(population)), k)
    winner = candidates[0]
    for i in candidates:
        if lengths[i] < lengths[winner]:
            winner = i
    return population[winner]


def order_crossover(p1, p2, rng, cuts=None):
    n = len(p1)
    if cuts is None:
        positions = rng.sample(range(n), 2)
        a = min(positions)
        b = max(positions)
    else:
        a = cuts[0]
        b = cuts[1]

    child = [None] * n
    for i in range(a, b + 1):
        child[i] = p1[i]

    reading_order = []
    for i in range(b + 1, n):
        reading_order.append(i)
    for i in range(0, b + 1):
        reading_order.append(i)

    remaining = []
    for i in reading_order:
        city = p2[i]
        if city not in child:
            remaining.append(city)

    k = 0
    for i in reading_order:
        if child[i] is None:
            child[i] = remaining[k]
            k = k + 1
    return child


def inversion(tour, rng):
    positions = rng.sample(range(len(tour)), 2)
    i = min(positions)
    j = max(positions)
    segment = tour[i : j + 1]
    segment.reverse()
    tour[i : j + 1] = segment


def ga(D, pop_size=100, generations=1000, pc=0.9, pm=0.5, k=5, elite=2, seed=1,
       mutation=inversion, time_limit=None):
    rng = random.Random(seed)
    n = len(D)
    t0 = time.perf_counter()

    population = []
    for _ in range(pop_size):
        population.append(random_tour(n, rng))

    history = []                      # her nesil için (geçen süre, en iyi uzunluk)
    for gen in range(generations + 1):
        lengths = []
        for tour in population:
            lengths.append(tour_length(tour, D))

        pairs = []
        for i in range(pop_size):
            pairs.append((lengths[i], i))
        pairs.sort()
        best_index = pairs[0][1]

        elapsed = time.perf_counter() - t0
        history.append((elapsed, lengths[best_index]))

        if gen == generations:
            break
        if time_limit is not None and elapsed >= time_limit:   # eklenen tek satır: süre bütçesi
            break

        new_population = []
        for e in range(elite):
            elite_index = pairs[e][1]
            new_population.append(population[elite_index][:])

        while len(new_population) < pop_size:
            p1 = tournament(population, lengths, k, rng)
            p2 = tournament(population, lengths, k, rng)
            if rng.random() < pc:
                child = order_crossover(p1, p2, rng)
            else:
                child = p1[:]
            if rng.random() < pm:
                mutation(child, rng)
            new_population.append(child)

        population = new_population

    return population[best_index], lengths[best_index], history


def genetic_algorithm(D, seed=0, time_limit=3.0):
    """deneyler.py'nin beklediği arayüz: (en_iyi_tur, en_iyi_uzunluk, gecmis)."""
    D_list = np.asarray(D).tolist()   # dersteki GA liste-listesi ile çalışır (numpy'dan daha hızlı)
    tour, length, history = ga(D_list, generations=10 ** 9, seed=seed, time_limit=time_limit)
    return np.array(tour), int(length), np.array(history)
