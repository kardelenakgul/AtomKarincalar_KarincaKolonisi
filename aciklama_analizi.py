"""ACO sonucunun NEDEN bu kadar iyi çıktığını sınayan ek analizler (savunma için).

Çalıştırma:  python aciklama_analizi.py        (yaklaşık 3 dk)
Çıktılar: sonuclar/aciklama_*.csv ve sonuclar/grafik6_ogrenme.png
"""
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aco import run_aco
from tsp_common import build_distance_matrix, read_opt_tour, read_tsp, tour_length

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sonuclar"
OUT.mkdir(exist_ok=True)
OPT = 21282
PARAMS = dict(n_ants=25, alpha=1.0, beta=5.0, rho=0.3, Q=1.0, elite_weight=0.0)   # deneyler.py ile aynı

D = build_distance_matrix(read_tsp(ROOT / "data" / "kroA100.tsp"))


def edges(tour):
    tour = list(tour)
    return {frozenset((a, b)) for a, b in zip(tour, tour[1:] + tour[:1])}


# 1) Tohum sağlamlığı: 1..20 ve 49 (3 sn/koşu) -----------------------------------------
print("1) Tohum sağlamlığı")
seeds = list(range(1, 21)) + [49]
rows, best_tour_all = [], None
for sd in seeds:
    tour, length, _ = run_aco(D, n_iter=10 ** 7, ls_mode="best", seed=sd, time_limit=3.0, **PARAMS)
    rows.append({"tohum": sd, "uzunluk": length, "sapma_%": round((length - OPT) / OPT * 100, 3)})
    if best_tour_all is None or length < tour_length(best_tour_all, D):
        best_tour_all = tour
df = pd.DataFrame(rows)
df.to_csv(OUT / "aciklama_tohum_saglamligi.csv", index=False)
print(df.to_string(index=False))
print(f"  Optimuma (21282) ulaşan: {(df['uzunluk'] == OPT).sum()}/{len(df)} | ortalama {df['uzunluk'].mean():.1f} "
      f"| en kötü {df['uzunluk'].max()} (sapma %{(df['uzunluk'].max() - OPT) / OPT * 100:.2f})")

# 2) Bulunan tur, optimal turla aynı mı? ----------------------------------------------
opt_tour = read_opt_tour(ROOT / "data" / "kroA100_opt.tour")
ortak = len(edges(best_tour_all) & edges(opt_tour))
print(f"\n2) Bulunan en iyi tur ile TSPLIB optimal turu: {ortak}/100 kenar ortak "
      f"(bulunan uzunluk {tour_length(best_tour_all, D)})")
print("   Not: run_aco yalnızca D matrisini alır; optimum değer ya da optimal tur algoritmaya hiç verilmez.")

# 3) Aynı tohum + sabit iterasyon sayısı -> deterministik mi? (tohum 49) -------------
r1 = run_aco(D, n_iter=400, ls_mode="best", seed=49, **PARAMS)[1]
r2 = run_aco(D, n_iter=400, ls_mode="best", seed=49, **PARAMS)[1]
print(f"\n3) Tohum 49, 400 iterasyon, iki kez çalıştırma: {r1} ve {r2} -> {'AYNI' if r1 == r2 else 'FARKLI'}")

# 4) Ablasyon: feromon gerçekten işe yarıyor mu? (alpha=0 => feromon yok sayılır) -----
print("\n4) Ablasyon (1.0 sn/koşu, 10 tohum): feromonlu (alpha=1) ve feromonsuz (alpha=0)")
abl = []
for ad, alpha in (("Feromonlu (alpha=1)", 1.0), ("Feromonsuz (alpha=0)", 0.0)):
    res = [run_aco(D, n_iter=10 ** 7, ls_mode="best", seed=sd, time_limit=1.0, **{**PARAMS, "alpha": alpha})[1]
           for sd in range(1, 11)]
    abl.append({"Sürüm": ad, "En iyi": min(res), "Ortalama": round(np.mean(res), 1),
                "En kötü": max(res), "Ort. sapma (%)": round((np.mean(res) - OPT) / OPT * 100, 2),
                "Optimuma varan": f"{sum(x == OPT for x in res)}/10"})
abl = pd.DataFrame(abl)
abl.to_csv(OUT / "aciklama_ablasyon.csv", index=False)
print(abl.to_string(index=False))

# 5) Öğrenme grafiği: karıncaların 2-opt ÖNCESİ ham tur uzunluğu, iterasyon başına --------
print("\n5) Öğrenme eğrileri (iterasyon bazlı, 10 tohum, 300 iterasyon)")
N_IT = 300
curves = {}
for ad, alpha in (("Feromonlu (alpha=1)", 1.0), ("Feromonsuz (alpha=0)", 0.0)):
    hs = [run_aco(D, n_iter=N_IT, ls_mode="best", seed=sd, **{**PARAMS, "alpha": alpha})[2] for sd in range(1, 11)]
    curves[ad] = np.array(hs)          # (10, N_IT, 4)
for ad, h in curves.items():
    print(f"  {ad}: ham ortalama it.1 = {h[:, 0, 2].mean():.0f} | it.50 = {h[:, 49, 2].mean():.0f} | "
          f"it.300 = {h[:, -1, 2].mean():.0f} ; en iyi (2-opt sonrası) it.1 = {h[:, 0, 1].mean():.0f} | "
          f"it.50 = {h[:, 49, 1].mean():.0f} | it.300 = {h[:, -1, 1].mean():.0f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
renk = {"Feromonlu (alpha=1)": "#1D4ED8", "Feromonsuz (alpha=0)": "#D97706"}
x = np.arange(1, N_IT + 1)
for ad, h in curves.items():
    axes[0].plot(x, h[:, :, 2].mean(axis=0), color=renk[ad], lw=2, label=ad)
    axes[1].plot(x, h[:, :, 1].mean(axis=0), color=renk[ad], lw=2, label=ad)
axes[0].set_title("Karıncaların ham tur uzunluğu (2-opt ÖNCESİ, ortalama)")
axes[0].set_ylabel("Ham tur uzunluğu"); axes[0].set_yscale("log")
axes[1].set_title("Şimdiye dek en iyi tur (2-opt sonrası, 10 koşu ortalaması)")
axes[1].set_ylabel("En iyi tur uzunluğu"); axes[1].axhline(OPT, color="#DC2626", ls="--", label=f"Optimum ({OPT})")
axes[1].set_ylim(OPT * 0.995, OPT * 1.10)
for ax in axes:
    ax.set_xlabel("İterasyon"); ax.grid(alpha=0.25, ls="--"); ax.legend(frameon=False)
fig.suptitle("Grafik 6: Feromon öğrenmesi — karıncalar rastgele turdan değil, yönlendirilmiş turlardan başlar")
fig.tight_layout(); fig.savefig(OUT / "grafik6_ogrenme.png", dpi=200); plt.close(fig)
print("\nBitti.")
