# Gezgin Satıcı Probleminin (kroA100) Hibrit Karınca Kolonisi Optimizasyonu (ACO + 2-opt) ile Çözümü

## Grup Bilgileri
* **Grup Adı:** [Atom Karıncalar]
* **Grup Üyeleri:**
  1. Kardelen Hatice Akgül — 251108026 — (https://github.com/kardelenakgul/AtomKarincalar_KarincaKolonisi)
  2. Elif Bilgin — 251108025 — https://github.com/elifbilgin866/AtomKarincalar_KarincaKolonisi
  3. Betül Çifci — 251108007 — https://github.com/Betul1400/AtomKarincalar_KarincaKolonisi

---

## Algoritma Özeti
Bu projede, kombinatoryal optimizasyonun NP-zor problemlerinden biri olan simetrik Öklid Gezgin Satıcı Problemi (**TSPLIB `kroA100`**, 100 şehir, bilinen optimum: `21.282`), **Hibrit Karınca Kolonisi Optimizasyonu ve `2-opt` Yerel Arama (`ACO + 2-opt`)** yaklaşımı ile çözülmüştür.

1. **Olasılıksal Tur Kurulumu (Keşif — ACO):** Her iterasyonda $m = 25$ karınca, rastgele başlangıç şehirlerinden başlayarak gidilmemiş şehirlere feromon yoğunluğu ($\tau^\alpha$) ve sezgisel yakınlık ($\eta^\beta$, $\eta_{ij} = 1/d_{ij}$) ağırlıklarına göre olasılıksal seçimle geçerli turlar oluşturur.
2. **Yerel Arama İyileştirmesi (Sömürü — `2-opt`):** Her iterasyonda o turun en kısa rotasını bulan karıncaya `2-opt` yerel arama operatörü uygulanarak tur içinde birbirini çapraz kesen kenarlar açılır ve rota uzunluğu düşürülür.
3. **Feromon Buharlaşması ve Güncellemesi:** Mevcut feromonlar $\tau_{ij} \leftarrow (1 - \rho)\tau_{ij}$ oranında buharlaştırılır; ardından tüm karıncalar kendi tur uzunluklarıyla ters orantılı biçimde ($Q / L_k$) kullandıkları kenarlara feromon bırakır.
4. **Parametreler ve Eşit Süre Bütçesi:** Veri sızıntısını önlemek amacıyla hiperparametreler (`n_ants=25`, `alpha=1.0`, `beta=5.0`, `rho=0.3`, `Q=1.0`) `berlin52` veri seti üzerinde ayarlanmış; `kroA100` üzerinde ise tüm rakip yöntemler (Rastgele Tur, En Yakın Komşu, `NN + 2-opt`, Genetik Algoritma ve Saf ACO) 10 farklı rastgele tohum (`seed` 1–10) ve eşit süre bütçesi (`3.0` sn/koşu) altında karşılaştırılmıştır.

---

## Proje Dosya Yapısı

```text

AtomKarincalar_KarincaKolonisi/
├── data/
│   ├── berlin52.tsp            # Ön parametre ayarı veri seti (52 şehir, optimum: 7.542)
│   ├── berlin52_opt.tour       # berlin52 resmi optimum tur dosyası
│   ├── kroA100.tsp             # Ana deney veri seti (100 şehir, optimum: 21.282)
│   └── kroA100_opt.tour        # kroA100 resmi optimum tur dosyası
├── sonuclar/
│   ├── berlin52_ayar.csv       # berlin52 (beta x rho) parametre ayarı tablosu
│   ├── sonuc_tablosu.csv       # 6 yöntemin kroA100 karşılaştırma özeti
│   ├── rho_tablosu.csv         # Buharlaşma oranı (rho) duyarlılık tablosu
│   ├── ilk_iterasyon.csv       # 1. iterasyon sonu vs. 3. saniye sonu karşılaştırması
│   ├── ham_sonuclar.csv        # Tohum bazlı ham tur uzunlukları
│   ├── grafik1_en_iyi_tur.png
│   ├── grafik2_yakinsama.png
│   ├── grafik3_rho_karsilastirma.png
│   ├── grafik4_yontem_karsilastirma.png
│   ├── grafik5_tur_karsilastirma.png
│   └── grafik6_ogrenme.png
├── aco.py                      # Hibrit ACO + 2-opt algoritma çekirdeği
├── ga_hoca.py                  # Karşılaştırma için Genetik Algoritma uygulaması
├── tsp_common.py               # TSPLIB okuyucu, Öklid mesafe matrisi, NN ve 2-opt araçları
├── deneyler.py                 # Doğrulama, parametre ayarı, deneyler ve grafik üretim betiği
└── README.md
