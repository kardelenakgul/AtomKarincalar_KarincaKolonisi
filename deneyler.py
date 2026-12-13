"""kroA100 üzerinde ACO (+2-opt) deneyleri, tablolar ve 4 zorunlu grafik.

Çalıştırma:
    python deneyler.py            # tam deney (README'deki süre bütçeleriyle)
    python deneyler.py --hizli    # birkaç saniyelik deneme çalıştırması (kodu denemek için)

Çıktılar `sonuclar/` klasörüne yazılır (CSV tabloları + PNG grafikler, 200 dpi).
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aco import run_aco
from ga_hoca import genetic_algorithm   # derste yazılan GA (süre bütçesi eklenmiş)
from tsp_common import (build_distance_matrix, nearest_neighbor, read_opt_tour, read_tsp,
                        tour_length, two_opt)

DATA = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent / "sonuclar"
OPT = {"kroA100": 21282, "berlin52": 7542}

# ---- Deney ayarları -------------------------------------------------------------------
N_RUNS = 10                       # her ayar için 10 farklı tohum
SEEDS = list(range(1, N_RUNS + 1))
TIME_LIMIT = 3.0                  # yöntem karşılaştırması: ACO ve GA'ya verilen süre (sn / koşu)
RHO_TIME_LIMIT = 0.5              # buharlaşma deneyi (2-opt'lu): sıkı bütçe (uzun sürede tüm ayarlar optimuma varır)
RHO_NONE_TIME_LIMIT = 2.0         # buharlaşma deneyi (2-opt'suz)
TUNE_TIME_LIMIT = 0.1             # berlin52 parametre ayarı bütçesi (sn / koşu)
RHO_VALUES = [0.02, 0.1, 0.3, 0.5, 0.8]
# Parametreler berlin52 üzerinde (ayar_berlin52) belirlenir, raporda kroA100 sonuçları verilir.
PARAMS = dict(n_ants=25, alpha=1.0, beta=5.0, rho=0.3, Q=1.0, elite_weight=0.0)


def deviation(length, name="kroA100"):
    return (length - OPT[name]) / OPT[name] * 100


def aco_runs(D, time_limit, ls_mode, **override):
    """ACO'yu 10 tohumla çalıştırır; (uzunluklar, geçmişler, turlar, süreler) döndürür."""
    params = {**PARAMS, **override}
    lengths, histories, tours, durations = [], [], [], []
    for seed in SEEDS:
        t0 = time.perf_counter()
        tour, length, hist = run_aco(D, n_iter=10 ** 7, ls_mode=ls_mode, seed=seed,
                                     time_limit=time_limit, **params)
        durations.append(time.perf_counter() - t0)
        lengths.append(length); histories.append(hist); tours.append(tour)
    return np.array(lengths), histories, tours, np.array(durations)


def summarize(name, lengths, durations, opt):
    return {"Yöntem": name, "En iyi": int(np.min(lengths)), "Ortalama": round(float(np.mean(lengths)), 1),
            "Standart sapma": round(float(np.std(lengths, ddof=1)), 1),
            "En iyi sapma (%)": round((np.min(lengths) - opt) / opt * 100, 2),
            "Ortalama sapma (%)": round((np.mean(lengths) - opt) / opt * 100, 2),
            "Süre (s/koşu)": round(float(np.mean(durations)), 3)}


# ---- 0) Doğrulama ---------------------------------------------------------------------
def dogrula():
    print("== Optimal tur doğrulaması ==")
    for name, opt in OPT.items():
        D = build_distance_matrix(read_tsp(DATA / f"{name}.tsp"))
        length = tour_length(read_opt_tour(DATA / f"{name}_opt.tour"), D)
        print(f"  {name}: optimal tur uzunluğu = {length} (beklenen {opt}) -> {'OK' if length == opt else 'HATA'}")
        assert length == opt, f"{name} doğrulaması başarısız"


# ---- 1) berlin52 üzerinde parametre ayarı --------------------------------------------
def ayar_berlin52():
    print("\n== berlin52 parametre ayarı (beta x rho) ==")
    D = build_distance_matrix(read_tsp(DATA / "berlin52.tsp"))
    rows = []
    for beta in (2.0, 3.0, 5.0):
        for rho in (0.1, 0.3, 0.5):
            res = [run_aco(D, n_iter=10 ** 7, ls_mode="best", seed=s, time_limit=TUNE_TIME_LIMIT,
                           **{**PARAMS, "beta": beta, "rho": rho})[1] for s in SEEDS]
            rows.append({"beta": beta, "rho": rho, "ortalama_sapma_%": round(deviation(np.mean(res), "berlin52"), 3),
                         "en_iyi": min(res), "en_kotu": max(res)})
    tablo = pd.DataFrame(rows)
    print(tablo.to_string(index=False))
    tablo.to_csv(OUT / "berlin52_ayar.csv", index=False)


# ---- 2) kroA100 ana deneyler ----------------------------------------------------------
def ana_deneyler():
    D = build_distance_matrix(read_tsp(DATA / "kroA100.tsp"))
    coords = read_tsp(DATA / "kroA100.tsp")
    opt = OPT["kroA100"]
    ham, summary = [], []

    # Rastgele tur (taban çizgisi): 10 farklı tohum
    rand_tours = [np.random.default_rng(sd).permutation(len(D)) for sd in SEEDS]
    rand_len = [tour_length(t, D) for t in rand_tours]
    summary.append(summarize("Rastgele tur", rand_len, [0.0] * N_RUNS, opt))

    # En yakın komşu ve NN + 2-opt: 10 farklı başlangıç şehri
    starts = np.random.default_rng(0).choice(len(D), size=N_RUNS, replace=False)
    nn_len, nn_time, nn2_len, nn2_time, nn_tours, nn2_tours = [], [], [], [], [], []
    for st in starts:
        t0 = time.perf_counter(); tour = nearest_neighbor(D, int(st)); t1 = time.perf_counter()
        nn_len.append(tour_length(tour, D)); nn_time.append(t1 - t0); nn_tours.append(tour)
        tour2 = two_opt(tour, D); nn2_len.append(tour_length(tour2, D)); nn2_tours.append(tour2)
        nn2_time.append(time.perf_counter() - t1 + (t1 - t0))
    summary.append(summarize("En yakın komşu", nn_len, nn_time, opt))
    summary.append(summarize("En yakın komşu + 2-opt", nn2_len, nn2_time, opt))

    # Genetik algoritma (derste yazılan)
    print("GA çalışıyor...")
    ga_len, ga_hist, ga_time = [], [], []
    for s in SEEDS:
        t0 = time.perf_counter(); _, l, h = genetic_algorithm(D, seed=s, time_limit=TIME_LIMIT)
        ga_len.append(l); ga_hist.append(h); ga_time.append(time.perf_counter() - t0)
    summary.append(summarize("Genetik algoritma (derste)", ga_len, ga_time, opt))

    # ACO (2-opt'suz) ve ACO + 2-opt
    print("ACO (2-opt'suz) çalışıyor...")
    none_len, none_hist, _, none_time = aco_runs(D, TIME_LIMIT, "none")
    summary.append(summarize("ACO (2-opt'suz)", none_len, none_time, opt))
    print("ACO + 2-opt çalışıyor...")
    ls_len, ls_hist, ls_tours, ls_time = aco_runs(D, TIME_LIMIT, "best")
    summary.append(summarize("ACO + 2-opt (sizin algoritmanız)", ls_len, ls_time, opt))

    tablo = pd.DataFrame(summary)
    print("\n== Yöntem karşılaştırma tablosu (kroA100, optimum 21282) ==")
    print(tablo.to_string(index=False))
    tablo.to_csv(OUT / "sonuc_tablosu.csv", index=False)

    # Buharlaşma oranı deneyi: 2-opt'lu (sıkı bütçe) ve 2-opt'suz sürüm
    print("\n== Buharlaşma (rho) deneyi ==")
    rho_dev = {"best": {}, "none": {}}
    rho_rows = []
    for mode, limit, etiket in (("best", RHO_TIME_LIMIT, "2-opt'lu"), ("none", RHO_NONE_TIME_LIMIT, "2-opt'suz")):
        for rho in RHO_VALUES:
            l, _, _, d = aco_runs(D, limit, mode, rho=rho)
            rho_dev[mode][rho] = [deviation(x) for x in l]
            rho_rows.append(summarize(f"{etiket} rho={rho}", l, d, opt))
    rho_tablo = pd.DataFrame(rho_rows)
    print(rho_tablo.to_string(index=False))
    rho_tablo.to_csv(OUT / "rho_tablosu.csv", index=False)

    ilk = [int(h[0, 1]) for h in ls_hist]
    pd.DataFrame({"tohum": SEEDS, "ilk_iterasyon": ilk, "son": ls_len}).to_csv(OUT / "ilk_iterasyon.csv", index=False)
    print(f"\nACO + 2-opt: 1. iterasyon sonu ortalama {np.mean(ilk):.0f} (sapma %{deviation(np.mean(ilk)):.2f}) "
          f"-> {TIME_LIMIT} sn sonunda ortalama {np.mean(ls_len):.0f} (sapma %{deviation(np.mean(ls_len)):.2f})")

    ham_df = pd.DataFrame({"tohum": SEEDS, "aco_2opt": ls_len, "aco_2opt_siz": none_len, "ga": ga_len})
    ham_df.to_csv(OUT / "ham_sonuclar.csv", index=False)

    # ---- Grafikler ----
    best_idx = int(np.argmin(ls_len)); best_tour = ls_tours[best_idx]
    grafik1(coords, best_tour, int(ls_len[best_idx]))
    grafik5(coords, [("Rastgele tur", rand_tours[0]),
                     ("En yakın komşu (en iyi başlangıç)", nn_tours[int(np.argmin(nn_len))]),
                     ("NN + 2-opt (en iyi başlangıç)", nn2_tours[int(np.argmin(nn2_len))]),
                     ("ACO + 2-opt (en iyi koşu)", best_tour)], D)
    grafik2(ls_hist, none_hist, ga_hist)
    grafik3(rho_dev)
    grafik4({"Rastgele\ntur": [deviation(x) for x in rand_len],
             "En yakın\nkomşu": [deviation(x) for x in nn_len],
             "NN +\n2-opt": [deviation(x) for x in nn2_len],
             "Genetik alg.\n(derste)": [deviation(x) for x in ga_len],
             "ACO\n(2-opt'suz)": [deviation(x) for x in none_len],
             "ACO +\n2-opt": [deviation(x) for x in ls_len]})


def grafik1(coords, tour, length):
    xy = coords[np.append(tour, tour[0])]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(xy[:, 0], xy[:, 1], "-", color="#1F2937", linewidth=1.2, zorder=1)
    ax.scatter(coords[:, 0], coords[:, 1], s=18, color="#1D4ED8", zorder=2, label="Şehirler")
    ax.scatter(*coords[tour[0]], s=80, color="#DC2626", zorder=3, label="Başlangıç şehri")
    ax.set_title(f"Grafik 1: kroA100 en iyi tur = {length} (optimumdan sapma %{deviation(length):.2f})")
    ax.set_xlabel("X koordinatı"); ax.set_ylabel("Y koordinatı"); ax.legend(); ax.grid(alpha=0.25, ls="--")
    fig.tight_layout(); fig.savefig(OUT / "grafik1_en_iyi_tur.png", dpi=200); plt.close(fig)


def grafik5(coords, panels, D):
    """Ek grafik: rastgele, NN, NN+2-opt ve ACO+2-opt turlarını yan yana gösterir."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (name, tour) in zip(axes.ravel(), panels):
        length = tour_length(tour, D)
        xy = coords[np.append(tour, tour[0])]
        ax.plot(xy[:, 0], xy[:, 1], "-", color="#1F2937", linewidth=0.9, zorder=1)
        ax.scatter(coords[:, 0], coords[:, 1], s=10, color="#1D4ED8", zorder=2)
        ax.set_title(f"{name}\nuzunluk {length} (sapma %{deviation(length):.2f})", fontsize=10)
        ax.set_xlabel("X koordinatı"); ax.set_ylabel("Y koordinatı"); ax.grid(alpha=0.2, ls="--")
    fig.suptitle("Grafik 5: kroA100 turlarının karşılaştırması")
    fig.tight_layout(); fig.savefig(OUT / "grafik5_tur_karsilastirma.png", dpi=200); plt.close(fig)


def _on_grid(histories, grid):
    """Her koşunun 'zamana göre en iyi uzunluk' eğrisini ortak zaman ızgarasına taşır (basamak fonksiyonu)."""
    out = []
    for h in histories:
        idx = np.searchsorted(h[:, 0], grid, side="right") - 1
        out.append(h[np.clip(idx, 0, None), 1])
    return np.array(out)


def grafik2(ls_hist, none_hist, ga_hist):
    grid = np.linspace(0.02, TIME_LIMIT, 300)
    fig, ax = plt.subplots(figsize=(8, 5))
    for hist, label, color in ((none_hist, "ACO (2-opt'suz) ortalama", "#059669"),
                               (ga_hist, "GA (derste) ortalama", "#D97706")):
        ax.plot(grid, _on_grid(hist, grid).mean(axis=0), color=color, lw=1.3, ls="-.", label=label)
    curves = _on_grid(ls_hist, grid)
    ax.fill_between(grid, curves.min(axis=0), curves.max(axis=0), color="#1D4ED8", alpha=0.25,
                    label="ACO + 2-opt en iyi–en kötü aralığı")
    ax.plot(grid, curves.mean(axis=0), color="#1D4ED8", lw=2, label="ACO + 2-opt ortalama (10 koşu)")
    ax.axhline(OPT["kroA100"], color="#DC2626", ls="--", label=f"Optimum ({OPT['kroA100']})")
    ax.set_ylim(OPT["kroA100"] * 0.99, OPT["kroA100"] * 1.30)
    ax.set_title("Grafik 2: kroA100 yakınsama grafiği (10 koşu)")
    ax.set_xlabel("Süre (saniye)"); ax.set_ylabel("En iyi tur uzunluğu")
    ax.legend(frameon=False); ax.grid(alpha=0.25, ls="--")
    fig.tight_layout(); fig.savefig(OUT / "grafik2_yakinsama.png", dpi=200); plt.close(fig)


def grafik3(rho_dev):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    for ax, mode, etiket, limit in ((axes[0], "best", "ACO + 2-opt", RHO_TIME_LIMIT),
                                    (axes[1], "none", "ACO (2-opt'suz)", RHO_NONE_TIME_LIMIT)):
        ax.boxplot(list(rho_dev[mode].values()), tick_labels=[f"ρ={r}" for r in rho_dev[mode]])
        ax.set_title(f"{etiket} ({limit} sn/koşu, 10 koşu)")
        ax.set_xlabel("Buharlaşma oranı (ρ)"); ax.set_ylabel("Optimumdan sapma (%)")
        ax.grid(alpha=0.25, ls="--", axis="y")
    fig.suptitle("Grafik 3: Buharlaşma oranının etkisi (kroA100)")
    fig.tight_layout(); fig.savefig(OUT / "grafik3_rho_karsilastirma.png", dpi=200); plt.close(fig)


def grafik4(dev):
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.boxplot(list(dev.values()), tick_labels=list(dev.keys()))
    ax.set_yscale("symlog", linthresh=1)
    ax.set_title("Grafik 4: Yöntem karşılaştırması (kroA100, 10 koşu)")
    ax.set_xlabel("Yöntem"); ax.set_ylabel("Optimumdan sapma (%) [symlog ölçek]"); ax.grid(alpha=0.25, ls="--", axis="y")
    fig.tight_layout(); fig.savefig(OUT / "grafik4_yontem_karsilastirma.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hizli", action="store_true", help="kısa süre bütçeleriyle deneme çalıştırması")
    args = ap.parse_args()
    if args.hizli:
        TIME_LIMIT, RHO_TIME_LIMIT, RHO_NONE_TIME_LIMIT, TUNE_TIME_LIMIT = 0.5, 0.15, 0.3, 0.05
    OUT.mkdir(exist_ok=True)
    dogrula()
    ayar_berlin52()
    ana_deneyler()
    print("\nBitti. Çıktılar:", OUT)
