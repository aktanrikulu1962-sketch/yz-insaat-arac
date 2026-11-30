# -*- coding: utf-8 -*-
"""MALIYET MODÜLÜ — toplam_maliyet_TL tahmini (regresyon)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

MODUL = "maliyet"
SAYISAL = ["alan_m2", "kat_sayisi", "insaat_yili"]
KATEGORIK = ["zemin_sinifi", "sehir"]
SUTUNLAR = SAYISAL + KATEGORIK          # proje_no ve sure_ay bilerek yok

X, y, gruplar = veri_yukle(MODUL)
X = X[SUTUNLAR]

# VARSAYIM: cv_olc bir sözlük döndürür ve içinde "mae" anahtarı vardır (düşük = iyi).
# Enerji örneğindeki anahtara göre değiştirin.
SKOR = "mae"


def on_isleme():
    return ColumnTransformer(
        [
            ("sayi", StandardScaler(), SAYISAL),
            ("metin", OneHotEncoder(handle_unknown="ignore"), KATEGORIK),
        ],
        remainder="drop",
    )


def pipeline(regresor):
    return Pipeline([("on", on_isleme()), ("model", regresor)])


def log_hedef(regresor):
    return TransformedTargetRegressor(
        regressor=pipeline(regresor), func=np.log1p, inverse_func=np.expm1
    )


adaylar = {
    "ridge": (pipeline(Ridge(alpha=1.0)), {"alpha": 1.0}),
    "rastgele_orman": (
        pipeline(RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
        {"n_estimators": 300},
    ),
    "ridge_log_hedef": (log_hedef(Ridge(alpha=1.0)), {"alpha": 1.0, "hedef": "log1p"}),
    "orman_log_hedef": (
        log_hedef(RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
        {"n_estimators": 300, "hedef": "log1p"},
    ),
}

taban = taban_olc(MODUL, X, y, gruplar)
print("TABAN:", taban)

sonuclar = {}
for ad, (model, _) in adaylar.items():
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)
    print(f"{ad}: {sonuclar[ad]}")

en_iyi_ad = min(sonuclar, key=lambda a: sonuclar[a][SKOR])
en_iyi_model, en_iyi_param = adaylar[en_iyi_ad]
print("SEÇİLEN:", en_iyi_ad)

en_iyi_model.fit(X, y)

sinirlar = [
    "Araç yalnızca eğitim verisindeki alan, kat sayısı ve yıl aralıklarında güvenilirdir; bu aralıkların dışındaki binalarda tahmin hızla bozulabilir.",
    "Eğitimde hiç görülmemiş bir şehir veya zemin sınıfı gelirse model o bilgiyi yok sayar ve tahmin yalnızca sayısal sütunlara dayanır, bu da hatayı artırabilir.",
    "Malzeme fiyatları ve enflasyon zamanla değiştiği için, eski yıllara ait verilerle eğitilmiş model güncel TL maliyetlerini olduğundan düşük tahmin edebilir.",
]

model_kaydet(
    MODUL, en_iyi_model, X, y,
    sonuclar[en_iyi_ad], taban,
    en_iyi_ad, en_iyi_param, sinirlar,
)
print("Kaydedildi: modules/maliyet/model/model.joblib ve meta.json")
