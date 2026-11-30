# -*- coding: utf-8 -*-
"""MALIYET MODÜLÜ — toplam_maliyet_TL tahmini (regresyon).

Çalıştırma (depo klasöründen):   python modules/maliyet/train.py
Üretir:  modules/maliyet/model/model.joblib  ve  modules/maliyet/model/meta.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # depo kökünü içe aktarma yoluna ekle

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

MODUL = "maliyet"
X, y, gruplar = veri_yukle(MODUL)

# 0) Doğrulamalar: görev tanımındaki sütunlarla birebir aynı olmalı, yasaklılar girmemeli.
BEKLENEN_SAYI = {"alan_m2", "kat_sayisi", "insaat_yili"}
BEKLENEN_KATEGORI = {"zemin_sinifi", "sehir"}
assert set(X.columns) == BEKLENEN_SAYI | BEKLENEN_KATEGORI, f"Beklenmeyen X sütunları: {list(X.columns)}"
assert not {"proje_no", "sure_ay"} & set(X.columns), "Yasaklı sütun X içinde!"

# 1) Ön işleme (Pipeline'ın İÇİNDE): metin -> one-hot, sayı -> standartlaştırma.
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()
assert set(kategori) == BEKLENEN_KATEGORI and set(sayi) == BEKLENEN_SAYI, \
    f"Sütun türleri beklenenden farklı: metin={kategori}, sayı={sayi}"

on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])


def pipe(regresor):
    return Pipeline([("on", on_isleme), ("model", regresor)])


def log_hedef(regresor):
    # log1p/expm1: hedef 0 olsa bile tanımlıdır; tahmin TL'ye geri çevrilir.
    return TransformedTargetRegressor(regressor=pipe(regresor), func=np.log1p, inverse_func=np.expm1)


def orman():
    return RandomForestRegressor(n_estimators=200, random_state=0)


# 2) Adaylar: basit (Ridge), esnek (rastgele orman) ve log-hedefli hâlleri.
adaylar = {
    "Ridge": (pipe(Ridge(alpha=1.0)), {"alpha": 1.0}),
    "Rastgele orman": (pipe(orman()), {"n_estimators": 200}),
}
# log1p yalnızca hedefin tamamı >= 0 ise tanımlıdır; veri bunu sağlamıyorsa log adayları eklenmez.
if y.min() >= 0:
    adaylar["Ridge + log hedef"] = (log_hedef(Ridge(alpha=1.0)), {"alpha": 1.0})
    adaylar["Rastgele orman + log hedef"] = (log_hedef(orman()), {"n_estimators": 200})
else:
    print(f"UYARI: hedefte negatif değer var (min={y.min()}); log hedefli adaylar atlandı.")

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, (model, _) in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# 3) En yüksek çapraz doğrulama R²'sine sahip adayı seç, TÜM veriyle eğit, kaydet.
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen][0].fit(X, y)

sinirlar = [
    f"Eğitim verisi yalnızca {len(X)} satır içerir; bu aralığın dışındaki alan, kat sayısı veya inşaat yılında tahmin güvenilmezdir.",
    "Eğitimde hiç görülmemiş bir şehir veya zemin sınıfı gelirse model o bilgiyi yok sayar ve tahmin yalnızca sayısal sütunlara dayanır.",
    "Yalnızca tablodaki beş özelliği görür; proje süresi, malzeme fiyatları ve işçilik gibi etkiler modelde yoktur, bu yüzden gerçek maliyet tahminden sapabilir.",
]
if "orman" in secilen:
    sinirlar.append("Rastgele orman eğitimde gördüğü maliyet aralığının dışına çıkamaz; çok büyük veya çok küçük projelerde tahmin sistematik olarak olduğundan düşük ya da yüksek kalır.")

model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={
        **adaylar[secilen][1],
        "on_isleme": "OneHotEncoder(handle_unknown=ignore) + StandardScaler",
        "hedef_donusumu": "log1p" if "log" in secilen else "yok",
        "cv": "GroupKFold(5)" if gruplar is not None else "KFold(5, shuffle, random_state=42)",
    },
    sinirlar=sinirlar,
)
