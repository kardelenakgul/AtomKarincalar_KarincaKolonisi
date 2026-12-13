"""Karınca Kolonisi Optimizasyonu (Ant System) + isteğe bağlı 2-opt — algoritmanın çekirdeği.

Temel fikir:
  * Her kenar (i, j) üzerinde bir feromon değeri tau[i, j] tutulur.
  * Karıncalar bir sonraki şehri olasılıkla seçer:  P_ij ~ tau_ij^alpha * eta_ij^beta,
    eta_ij = 1 / d_ij (yakınlık bilgisi).
  * İterasyon sonunda feromon buharlaşır (rho) ve kısa tur bulan karıncalar iz bırakır (Q / L).
  * ls_mode: "none" -> yerel arama yok | "best" -> iterasyonun en iyi karıncasına 2-opt
             | "all" -> bütün karıncalara 2-opt
"""
import time

import numpy as np

from tsp_common import nearest_neighbor, tour_length, two_opt


def build_tours(choice_info, n_ants, rng):
    """Tüm karıncaların turunu aynı anda (NumPy ile) kurar.

    choice_info = tau^alpha * eta^beta (iterasyon başına bir kez hesaplanır).
    Her adımda ziyaret edilmiş şehirlerin ağırlığı 0 yapılır, kalanlar arasında
    rulet tekerleği seçimi uygulanır.
    """
    n = len(choice_info)
    ants = np.arange(n_ants)
    tours = np.empty((n_ants, n), dtype=np.int64)
    tours[:, 0] = rng.integers(0, n, size=n_ants)          # rastgele başlangıç şehri
    visited = np.zeros((n_ants, n), dtype=bool)
    visited[ants, tours[:, 0]] = True

    for step in range(1, n):
        current = tours[:, step - 1]
        weights = choice_info[current] * ~visited          # (n_ants, n), ziyaret edilenler 0
        cum = np.cumsum(weights, axis=1)
        r = rng.random(n_ants) * cum[:, -1]                # rulet: [0, toplam) aralığında nokta
        nxt = np.minimum((cum < r[:, None]).sum(axis=1), n - 1)
        tours[:, step] = nxt
        visited[ants, nxt] = True
    return tours


def tour_lengths(tours, D):
    """Her satırı bir tur olan matrisin tur uzunluklarını döndürür."""
    return D[tours, np.roll(tours, -1, axis=1)].sum(axis=1)


def update_pheromones(tau, tours, lengths, rho, Q, best_tour=None, best_len=None, elite_weight=0.0):
    """Buharlaşma: tau *= (1 - rho). Sonra her tur kenarlarına Q/L kadar feromon eklenir.
    elite_weight > 0 ise küresel en iyi tura ek (elitist) ödül verilir."""
    tau *= (1.0 - rho)
    for tour, length in zip(tours, lengths):
        a, b = tour, np.roll(tour, -1)
        tau[a, b] += Q / length
        tau[b, a] += Q / length
    if elite_weight > 0 and best_tour is not None:
        a, b = best_tour, np.roll(best_tour, -1)
        tau[a, b] += elite_weight * Q / best_len
        tau[b, a] += elite_weight * Q / best_len


def run_aco(D, n_ants=25, n_iter=1000, alpha=1.0, beta=3.0, rho=0.1, Q=1.0,
            ls_mode="best", elite_weight=0.0, seed=0, time_limit=None):
    """ACO'yu çalıştırır. time_limit (sn) verilirse süre dolunca durur.

    Döndürür: en iyi tur, en iyi uzunluk, geçmiş. Geçmişin her satırı bir iterasyondur:
    [geçen süre, şimdiye dek en iyi uzunluk, karıncaların ham ortalama uzunluğu, ham en iyi uzunluk]
    (ham = 2-opt UYGULANMADAN önce; feromonun karıncaları nasıl yönlendirdiğini gösterir).
    """
    rng = np.random.default_rng(seed)
    n = len(D)
    eta = np.zeros((n, n))
    eta[D > 0] = 1.0 / D[D > 0]

    nn_len = tour_length(nearest_neighbor(D, 0), D)
    tau = np.full((n, n), n_ants / nn_len)                 # başlangıç feromonu: m / C_nn

    best_tour, best_len = None, np.inf
    history = []
    t0 = time.perf_counter()

    for it in range(n_iter):
        choice_info = (tau ** alpha) * (eta ** beta)
        tours = build_tours(choice_info, n_ants, rng)
        lengths = tour_lengths(tours, D)
        raw_mean, raw_best = float(lengths.mean()), int(lengths.min())   # 2-opt öncesi

        if ls_mode == "best":
            k = int(lengths.argmin())
            tours[k] = two_opt(tours[k], D)
            lengths[k] = tour_length(tours[k], D)
        elif ls_mode == "all":
            for k in range(n_ants):
                tours[k] = two_opt(tours[k], D)
            lengths = tour_lengths(tours, D)

        k = int(lengths.argmin())
        if lengths[k] < best_len:
            best_len, best_tour = int(lengths[k]), tours[k].copy()

        update_pheromones(tau, tours, lengths, rho, Q, best_tour, best_len, elite_weight)
        elapsed = time.perf_counter() - t0
        history.append((elapsed, best_len, raw_mean, raw_best))
        if time_limit is not None and elapsed >= time_limit:
            break

    return best_tour, int(best_len), np.array(history)
