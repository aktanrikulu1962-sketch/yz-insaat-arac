# Kiriş Sehim Tahmini — Eğitim Yönergesi

Malzeme, kesit ve yüke göre kirişin orta nokta sehimi (mm).

## 1. Ne yapacaksınız?



`modules/sehim/train.py` dosyasını yazıp çalıştırarak `modules/sehim/model/` klasöründe iki dosya üreteceksiniz: `model.joblib` (eğitilmiş model) ve `meta.json` (modelin kimliği ve başarısı). Streamlit uygulaması bu iki dosyayı okuyup formu kendisi kurar; arayüz kodu yazmanız gerekmez.

Örnek olarak `modules/enerji/train.py` dosyasına bakın; `modules/sehim/train.py` içindeki üç TODO'yu doldurmanız yeterlidir.

## 2. Veri

Dosya: `modules/sehim/data/sehim_egitim.csv` (400 satır). Bu dosya **VeriPaketi_<öğrenci numaranız>** ile size verilir ve SİZE ÖZELDİR; her öğrencinin verisi farklıdır. Paketi depoya kopyalamadıysanız README adım 2'ye bakın. Test verisi sizde yoktur; modeliniz, sizde olmayan ve hocaya ait gizli bir test verisiyle ölçülür. Başka birinin veri dosyasını ya da model dosyasını kullanırsanız test betiği bunu `[HATA]` olarak gösterir; dosyaların içeriğini değiştirmeyin.

| Sütun | Tür | Rol |
|---|---|---|
| `kiris_no` | kimlik | Kullanmayın |
| `malzeme` | metin (Çelik/Beton/Ahşap) | Girdi |
| `kesit_tipi` | metin | Girdi |
| `aciklik_m` | sayı | Girdi |
| `yayili_yuk_kNm` | sayı | Girdi |
| `noktasal_yuk_kN` | sayı | Girdi (0 olabilir) |
| `kesit_genislik_m` | sayı | Girdi |
| `kesit_yukseklik_m` | sayı | Girdi |
| `atalet_momenti_m4` | sayı | Kullanmayın — kesitten türetilir, uygulama formunda yok |
| `izin_verilen_sehim_mm` | sayı | Kullanmayın — açıklıktan hesaplanan sınır (L/300) |
| `sehim_mm` | sayı | HEDEF — orta nokta sehimi (mm) |
| `sinir_asimi` | 0/1 | KULLANMAYIN — hedeften türetilmiştir |

## 3. Sözleşme (değiştirilemez)

- Görev: regresyon (sayı tahmini). Hedef: `sehim_mm`. Birim: mm.
- Girdiler, bu sırayla: `malzeme`, `kesit_tipi`, `aciklik_m`, `yayili_yuk_kNm`, `noktasal_yuk_kN`, `kesit_genislik_m`, `kesit_yukseklik_m`.
- Model, bu sütunları ham hâliyle (metinler metin olarak) içeren bir tabloyu doğrudan kabul eden **tek bir sklearn Pipeline** olmalıdır. Ön işleme Pipeline'ın içinde olmalıdır.
- Çapraz doğrulama: `KFold(5, shuffle=True, random_state=42)`; `cv_olc` bunu sizin yerinize yapar.
- Kullanılan ölçütler: `r2`, `mae` ve `rmse`.

## 4. Adımlar

1. `veri_yukle("sehim")` ile X, y ve gruplar alınır.
2. Ön işleme (`OneHotEncoder`, `StandardScaler`) ve Pipeline kurulur.
3. `taban_olc` ile hiçbir şey öğrenmeyen taban model ölçülür.
4. En az iki aday model `cv_olc` ile karşılaştırılır (biri basit, biri daha esnek).
5. En iyisi seçilir, **tüm veriyle** fit edilir.
6. `model_kaydet` ile kaydedilir; `sinirlar` bölümüne aracın ne zaman yanıltacağı yazılır.
7. `python tools/test_modul.py sehim` çalıştırılır; tüm kontroller `[ok]` olmalıdır.
8. Depoya yüklenir (`git add`, `git commit`, `git push`), Streamlit sayfasında bir tahmin denenir.

## 5. İpuçları

- Sehim, açıklığın dördüncü kuvvetiyle ve yükle çarpımsal olarak artar; hedef 0,1 mm ile 130 mm arasında çok çarpıktır. Düz lineer model kısa kirişlerde negatif sehim üretebilir. Hedefin logaritmasını öğrenmek bu sorunu çözer; Hafta 5'te gördüğünüz dört yaklaşımı hatırlayın.
- Ağaç tabanlı modeller fiziksel ilişkiyi yakalar ama eğitim aralığı dışına çıkamaz; ikisini de deneyin.

## 6. Tuzaklar

- `sinir_asimi` doğrudan `sehim_mm > izin_verilen_sehim_mm` karşılaştırmasıdır; girdi yaparsanız hedefi sızdırırsınız.
- Negatif sehim fiziksel olarak anlamsızdır; test betiği eğitim verisinde negatif tahmin görürse hata verir.

## 7. Başarı ölçütü

Test betiği, sizde olmayan gizli test verisiyle modelinizi ölçer.

| Ölçüt | Geçer | Ek puan hedefi |
|---|---|---|
| Gizli test R² | ≥ 0.62 | ≥ 0.84 |

`python tools/test_modul.py sehim` komutu eşikleri ve kontrolleri size gösterir; gizli test sonucunu yalnızca öğretim üyesi görür. Kontrollerden biri `[HATA]` verirse (örneğin farklı scikit-learn sürümü) modül geçmez, çünkü uygulamada çalışmaz.

## 8. Raporda bu modül için isteyeceğimiz bilgiler

1. Hangi algoritmaları denediniz ve neden bunu seçtiniz?
2. Çapraz doğrulama ve taban model sonuçları (`meta.json` içindeki sayılar).
3. Modeliniz hangi durumlarda yanılır? (`sinirlar` bölümüyle tutarlı olsun.)
4. Yapay zekâ asistanından aldığınız en önemli yardım ve onu düzeltmeniz gereken bir hata.

Kodun içeriğini açıklamanız gerekmez; modelin doğru ve tutarlı çalışması ve raporunuz değerlendirilir.

## 9. Yapay zekâ asistanına verebileceğiniz hazır istem

Aşağıdaki metni bir yapay zekâ asistanına yapıştırıp çıktısını `modules/sehim/train.py` içine uygulayabilirsiniz. Asistanın yazdığı kodu çalıştırmadan önce okuyun; yasaklı sütunları kullanıp kullanmadığına bakın.

```text
Bir Python projesinde `modules/sehim/train.py` dosyasını tamamlamama yardım et.

Bağlam: Depoda `core/yardimci.py` içinde şu hazır işlevler var: `veri_yukle(modul)` (X, y, gruplar döndürür), `cv_olc(modul, model, X, y, gruplar)`, `taban_olc(modul, X, y, gruplar)` ve `model_kaydet(modul, model, X, y, cv, taban, algoritma, parametreler, sinirlar)`. Çalışan bir örnek `modules/enerji/train.py` içindedir; aynı yapıyı izle.

Görev: `sehim` modülü için regresyon (sayı tahmini). Girdi sütunları tam olarak şunlar: malzeme, kesit_tipi, aciklik_m, yayili_yuk_kNm, noktasal_yuk_kN, kesit_genislik_m, kesit_yukseklik_m. Hedef: `sehim_mm`.

Kurallar:
- Tüm ön işleme (metin sütunları için OneHotEncoder(handle_unknown="ignore"), sayılar için StandardScaler) bir sklearn Pipeline'ın içinde olsun; model ham X DataFrame'ini doğrudan alabilsin.
- Önce taban_olc ile taban modeli ölç, sonra en az iki farklı adayı cv_olc ile karşılaştır (biri basit, biri daha esnek).
- Hedefin logaritmasını alıp tahmini geri çeviren (TransformedTargetRegressor) bir adayı da dene.
- En iyi adayı çapraz doğrulama sonucuna göre seç, TÜM veriyle fit et ve model_kaydet ile kaydet. `sinirlar` listesine aracın ne zaman yanıltabileceğini anlatan en az iki tam cümle yaz.
- Yasaklı sütunlar (girdi yapma): `kiris_no`, `atalet_momenti_m4`, `izin_verilen_sehim_mm`, `sinir_asimi`.

Kodu satır satır açıkla ve çalıştırdığımda hangi çıktıyı görmem gerektiğini söyle.
```
