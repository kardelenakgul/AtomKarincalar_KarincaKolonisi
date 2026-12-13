"""Ortak TSP yardımcıları: veri okuma, mesafe, tur uzunluğu, en yakın komşu, 2-opt.

Yönerge bu fonksiyonların derste yazılan koddan alınmasına izin veriyor.
Algoritmanın çekirdeği (ACO) aco.py içindedir.
"""
from pathlib import Path

import numpy as np


def read_tsp(path):
    """TSPLIB .tsp dosyasından şehir koordinatlarını (n, 2) dizisi olarak okur."""
    coords, in_coords = [], False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("NODE_COORD_SECTION"):
            in_coords = True
        elif line == "EOF":
            break
        elif in_coords and line:
            parts = line.split()
            coords.append((float(parts[1]), float(parts[2])))
    return np.array(coords)


def read_opt_tour(path):
    """TSPLIB .tour dosyasını okur; şehir numaralarını 0 tabanlı döndürür."""
    tour, in_tour = [], False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("TOUR_SECTION"):
            in_tour = True
        elif in_tour:
            if line in ("-1", "EOF", ""):
                break
            tour.append(int(line) - 1)
    return np.array(tour)


def build_distance_matrix(coords):
    """TSPLIB EUC_2D: Öklid mesafesi, en yakın tam sayıya yuvarlanır (int(d + 0.5))."""
    diff = coords[:, None, :] - coords[None, :, :]
    return (np.sqrt((diff ** 2).sum(axis=2)) + 0.5).astype(np.int64)


def tour_length(tour, D):
    """Kapalı turun toplam uzunluğu (son şehirden başa dönüş dahil)."""
    tour = np.asarray(tour)
    return int(D[tour, np.roll(tour, -1)].sum())


def nearest_neighbor(D, start=0):
    """En yakın komşu: her adımda ziyaret edilmemiş en yakın şehre git."""
    n = len(D)
    visited = np.zeros(n, dtype=bool)
    tour = [start]
    visited[start] = True
    for _ in range(n - 1):
        dist = D[tour[-1]].astype(float)
        dist[visited] = np.inf
        nxt = int(dist.argmin())
        tour.append(nxt)
        visited[nxt] = True
    return np.array(tour)


def two_opt(tour, D):
    """2-opt yerel arama (her i için en iyi j'yi seçen, NumPy ile vektörleştirilmiş sürüm).

    (a,b) ve (c,d) kenarlarını (a,c) ve (b,d) ile değiştirmek turu kısaltıyorsa
    b..c arasındaki parçayı ters çevirir. Hiçbir iyileştirme kalmayana dek tekrarlar.
    """
    tour = np.array(tour)
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            a, b = tour[i - 1], tour[i]
            js = np.arange(i + 1, n)
            c, d = tour[js], tour[(js + 1) % n]
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]   # < 0 ise tur kısalır
            k = int(delta.argmin())
            if delta[k] < 0:
                j = js[k]
                tour[i:j + 1] = tour[i:j + 1][::-1].copy()
                improved = True
    return tour
