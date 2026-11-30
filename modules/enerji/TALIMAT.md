# Bina Enerji Tüketimi Tahmini — Eğitim Yönergesi

Bina, yalıtım ve sistem özelliklerine göre yıllık enerji tüketimi (kWh/m²) ve enerji sınıfı.

## 1. Ne yapacaksınız?

**Bu modül size örnek olarak hazır verilmiştir.** `python modules/enerji/train.py` komutunu çalıştırıp çıktıyı okuyun, kodu inceleyin; diğer modülleri aynı iskeletle yazacaksınız. Aşağıdaki yönerge diğer modüllerdeki yapının aynısıdır.

`modules/enerji/train.py` dosyasını yazıp çalıştırarak `modules/enerji/model/` klasöründe iki dosya üreteceksiniz: `model.joblib` (eğitilmiş model) ve `meta.json` (modelin kimliği ve başarısı). Streamlit uygulaması bu iki dosyayı okuyup formu kendisi kurar; arayüz kodu yazmanız gerekmez.

## 2. Veri

Dosya: `modules/enerji/data/enerji_egitim.csv` (160 satır). Bu modülün verisi depoyla birlikte gelir ve herkeste aynıdır.

| Sütun | Tür | Rol |
|---|---|---|
| `bina_no` | kimlik | Kullanmayın |
| `bina_tipi` | metin | Girdi |
| `iklim_bolgesi` | metin | Girdi |
| `cephe_yonu` | metin | Girdi |
| `kat_sayisi` | sayı | Girdi |
| `bina_yasi` | sayı | Girdi |
| `brut_alan_m2` | sayı | Girdi |
| `pencere_orani` | sayı (0–1) | Girdi |
| `hava_sizintisi_ACH` | sayı | Girdi — hava değişim hızı |
| `yalitim_turu` | metin | Girdi |
| `yalitim_kalinlik_cm` | sayı | Girdi |
| `isitma_sistemi` | metin | Girdi |
| `enerji_tuk_kWh_m2` | sayı | HEDEF |
| `co2_emisyon_kg_m2` | sayı | KULLANMAYIN — enerjiden türetilir |
| `ep_sinifi` | A–F | KULLANMAYIN — hedefin sınıf hâli |

## 3. Sözleşme (değiştirilemez)

- Görev: regresyon (sayı tahmini). Hedef: `enerji_tuk_kWh_m2`. Birim: kWh/m².
- Girdiler, bu sırayla: `bina_tipi`, `iklim_bolgesi`, `cephe_yonu`, `kat_sayisi`, `bina_yasi`, `brut_alan_m2`, `pencere_orani`, `hava_sizintisi_ACH`, `yalitim_turu`, `yalitim_kalinlik_cm`, `isitma_sistemi`.
- Model, bu sütunları ham hâliyle (metinler metin olarak) içeren bir tabloyu doğrudan kabul eden **tek bir sklearn Pipeline** olmalıdır. Ön işleme Pipeline'ın içinde olmalıdır.
- Çapraz doğrulama: `KFold(5, shuffle=True, random_state=42)`; `cv_olc` bunu sizin yerinize yapar.
- Kullanılan ölçütler: `r2`, `mae` ve `rmse`.

## 4. Adımlar

1. `veri_yukle("enerji")` ile X, y ve gruplar alınır.
2. Ön işleme (`OneHotEncoder`, `StandardScaler`) ve Pipeline kurulur.
3. `taban_olc` ile hiçbir şey öğrenmeyen taban model ölçülür.
4. En az iki aday model `cv_olc` ile karşılaştırılır (biri basit, biri daha esnek).
5. En iyisi seçilir, **tüm veriyle** fit edilir.
6. `model_kaydet` ile kaydedilir; `sinirlar` bölümüne aracın ne zaman yanıltacağı yazılır.
7. `python tools/test_modul.py enerji` çalıştırılır; tüm kontroller `[ok]` olmalıdır.
8. Depoya yüklenir (`git add`, `git commit`, `git push`), Streamlit sayfasında bir tahmin denenir.

## 5. İpuçları

- Bu modül örnek olarak size hazır verilmiştir: `modules/enerji/train.py` dosyasını okuyun, kendi modüllerinizde aynı iskeleti kullanın.

## 6. Tuzaklar

- Veri yalnızca 160 satır; küçük veride sonuçlar bölmeye duyarlıdır.

## 7. Başarı ölçütü

Test betiği, sizde olmayan gizli test verisiyle modelinizi ölçer.

| Ölçüt | Geçer | Ek puan hedefi |
|---|---|---|
| Gizli test R² | ≥ 0.8 | ≥ 0.93 |

`python tools/test_modul.py enerji` komutu eşikleri ve kontrolleri size gösterir; gizli test sonucunu yalnızca öğretim üyesi görür. Kontrollerden biri `[HATA]` verirse (örneğin farklı scikit-learn sürümü) modül geçmez, çünkü uygulamada çalışmaz.

## 8. Raporda bu modül için isteyeceğimiz bilgiler

1. Hangi algoritmaları denediniz ve neden bunu seçtiniz?
2. Çapraz doğrulama ve taban model sonuçları (`meta.json` içindeki sayılar).
3. Modeliniz hangi durumlarda yanılır? (`sinirlar` bölümüyle tutarlı olsun.)
4. Yapay zekâ asistanından aldığınız en önemli yardım ve onu düzeltmeniz gereken bir hata.

Kodun içeriğini açıklamanız gerekmez; modelin doğru ve tutarlı çalışması ve raporunuz değerlendirilir.

## 9. Yapay zekâ asistanına verebileceğiniz hazır istem

Aşağıdaki metni bir yapay zekâ asistanına yapıştırıp çıktısını `modules/enerji/train.py` içine uygulayabilirsiniz. Asistanın yazdığı kodu çalıştırmadan önce okuyun; yasaklı sütunları kullanıp kullanmadığına bakın.

```text
Bir Python projesinde `modules/enerji/train.py` dosyasını tamamlamama yardım et.

Bağlam: Depoda `core/yardimci.py` içinde şu hazır işlevler var: `veri_yukle(modul)` (X, y, gruplar döndürür), `cv_olc(modul, model, X, y, gruplar)`, `taban_olc(modul, X, y, gruplar)` ve `model_kaydet(modul, model, X, y, cv, taban, algoritma, parametreler, sinirlar)`. Çalışan bir örnek `modules/enerji/train.py` içindedir; aynı yapıyı izle.

Görev: `enerji` modülü için regresyon (sayı tahmini). Girdi sütunları tam olarak şunlar: bina_tipi, iklim_bolgesi, cephe_yonu, kat_sayisi, bina_yasi, brut_alan_m2, pencere_orani, hava_sizintisi_ACH, yalitim_turu, yalitim_kalinlik_cm, isitma_sistemi. Hedef: `enerji_tuk_kWh_m2`.

Kurallar:
- Tüm ön işleme (metin sütunları için OneHotEncoder(handle_unknown="ignore"), sayılar için StandardScaler) bir sklearn Pipeline'ın içinde olsun; model ham X DataFrame'ini doğrudan alabilsin.
- Önce taban_olc ile taban modeli ölç, sonra en az iki farklı adayı cv_olc ile karşılaştır (biri basit, biri daha esnek).
- Hedefin logaritmasını alıp tahmini geri çeviren (TransformedTargetRegressor) bir adayı da dene.
- En iyi adayı çapraz doğrulama sonucuna göre seç, TÜM veriyle fit et ve model_kaydet ile kaydet. `sinirlar` listesine aracın ne zaman yanıltabileceğini anlatan en az iki tam cümle yaz.
- Yasaklı sütunlar (girdi yapma): `bina_no`, `co2_emisyon_kg_m2`, `ep_sinifi`.

Kodu satır satır açıkla ve çalıştırdığımda hangi çıktıyı görmem gerektiğini söyle.
```
