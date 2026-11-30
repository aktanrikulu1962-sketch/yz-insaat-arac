# İnşaat Maliyet Tahmini — Eğitim Yönergesi

Alan, kat sayısı, yapım yılı, zemin sınıfı ve şehre göre toplam proje maliyeti.

## 1. Ne yapacaksınız?



`modules/maliyet/train.py` dosyasını yazıp çalıştırarak `modules/maliyet/model/` klasöründe iki dosya üreteceksiniz: `model.joblib` (eğitilmiş model) ve `meta.json` (modelin kimliği ve başarısı). Streamlit uygulaması bu iki dosyayı okuyup formu kendisi kurar; arayüz kodu yazmanız gerekmez.

Örnek olarak `modules/enerji/train.py` dosyasına bakın; `modules/maliyet/train.py` içindeki üç TODO'yu doldurmanız yeterlidir.

## 2. Veri

Dosya: `modules/maliyet/data/maliyet_egitim.csv` (400 satır). Bu dosya **VeriPaketi_<öğrenci numaranız>** ile size verilir ve SİZE ÖZELDİR; her öğrencinin verisi farklıdır. Paketi depoya kopyalamadıysanız README adım 2'ye bakın. Test verisi sizde yoktur; modeliniz, sizde olmayan ve hocaya ait gizli bir test verisiyle ölçülür. Başka birinin veri dosyasını ya da model dosyasını kullanırsanız test betiği bunu `[HATA]` olarak gösterir; dosyaların içeriğini değiştirmeyin.

| Sütun | Tür | Rol |
|---|---|---|
| `proje_no` | kimlik | Kullanmayın |
| `sehir` | metin | Girdi |
| `alan_m2` | sayı | Girdi — toplam inşaat alanı |
| `kat_sayisi` | sayı | Girdi |
| `zemin_sinifi` | metin (A–D) | Girdi |
| `insaat_yili` | sayı | Girdi |
| `sure_ay` | sayı | KULLANMAYIN — proje süresi, maliyetle birlikte belirlenir (bkz. Tuzaklar) |
| `toplam_maliyet_TL` | sayı | HEDEF |

## 3. Sözleşme (değiştirilemez)

- Görev: regresyon (sayı tahmini). Hedef: `toplam_maliyet_TL`. Birim: TL.
- Girdiler, bu sırayla: `alan_m2`, `kat_sayisi`, `insaat_yili`, `zemin_sinifi`, `sehir`.
- Model, bu sütunları ham hâliyle (metinler metin olarak) içeren bir tabloyu doğrudan kabul eden **tek bir sklearn Pipeline** olmalıdır. Ön işleme Pipeline'ın içinde olmalıdır.
- Çapraz doğrulama: `KFold(5, shuffle=True, random_state=42)`; `cv_olc` bunu sizin yerinize yapar.
- Kullanılan ölçütler: `r2`, `mae` ve `rmse`.

## 4. Adımlar

1. `veri_yukle("maliyet")` ile X, y ve gruplar alınır.
2. Ön işleme (`OneHotEncoder`, `StandardScaler`) ve Pipeline kurulur.
3. `taban_olc` ile hiçbir şey öğrenmeyen taban model ölçülür.
4. En az iki aday model `cv_olc` ile karşılaştırılır (biri basit, biri daha esnek).
5. En iyisi seçilir, **tüm veriyle** fit edilir.
6. `model_kaydet` ile kaydedilir; `sinirlar` bölümüne aracın ne zaman yanıltacağı yazılır.
7. `python tools/test_modul.py maliyet` çalıştırılır; tüm kontroller `[ok]` olmalıdır.
8. Depoya yüklenir (`git add`, `git commit`, `git push`), Streamlit sayfasında bir tahmin denenir.

## 5. İpuçları

- Hedef (TL) çok geniş bir aralığa yayılır ve alanla birlikte orantılı büyür. Hedefin logaritmasını öğrenip tahmini geri çevirmek (`TransformedTargetRegressor`) bu tür verilerde çoğu zaman fark yaratır; deneyin ve karşılaştırın.
- Lineer model hızlı bir taban verir; ağaç tabanlı bir model (Gradient Boosting, Rastgele Orman) etkileşimleri yakalayabilir. Hangisinin daha iyi olduğunu çapraz doğrulama söyler, tahmininiz değil.

## 6. Tuzaklar

- `sure_ay` bir girdi gibi görünür ama maliyet ve süre aynı proje bilgisinden birlikte çıkar; tasarım aşamasında elinizde olmayan bir değerle maliyet tahmin eden araç gerçekte kullanılamaz.
- Şehir sütunu sekiz değer alır; one-hot kodlamada yeni bir şehir gelirse hata vermemesi için `handle_unknown="ignore"` kullanın.

## 7. Başarı ölçütü

Test betiği, sizde olmayan gizli test verisiyle modelinizi ölçer.

| Ölçüt | Geçer | Ek puan hedefi |
|---|---|---|
| Gizli test R² | ≥ 0.85 | ≥ 0.92 |

`python tools/test_modul.py maliyet` komutu eşikleri ve kontrolleri size gösterir; gizli test sonucunu yalnızca öğretim üyesi görür. Kontrollerden biri `[HATA]` verirse (örneğin farklı scikit-learn sürümü) modül geçmez, çünkü uygulamada çalışmaz.

## 8. Raporda bu modül için isteyeceğimiz bilgiler

1. Hangi algoritmaları denediniz ve neden bunu seçtiniz?
2. Çapraz doğrulama ve taban model sonuçları (`meta.json` içindeki sayılar).
3. Modeliniz hangi durumlarda yanılır? (`sinirlar` bölümüyle tutarlı olsun.)
4. Yapay zekâ asistanından aldığınız en önemli yardım ve onu düzeltmeniz gereken bir hata.

Kodun içeriğini açıklamanız gerekmez; modelin doğru ve tutarlı çalışması ve raporunuz değerlendirilir.

## 9. Yapay zekâ asistanına verebileceğiniz hazır istem

Aşağıdaki metni bir yapay zekâ asistanına yapıştırıp çıktısını `modules/maliyet/train.py` içine uygulayabilirsiniz. Asistanın yazdığı kodu çalıştırmadan önce okuyun; yasaklı sütunları kullanıp kullanmadığına bakın.

```text
Bir Python projesinde `modules/maliyet/train.py` dosyasını tamamlamama yardım et.

Bağlam: Depoda `core/yardimci.py` içinde şu hazır işlevler var: `veri_yukle(modul)` (X, y, gruplar döndürür), `cv_olc(modul, model, X, y, gruplar)`, `taban_olc(modul, X, y, gruplar)` ve `model_kaydet(modul, model, X, y, cv, taban, algoritma, parametreler, sinirlar)`. Çalışan bir örnek `modules/enerji/train.py` içindedir; aynı yapıyı izle.

Görev: `maliyet` modülü için regresyon (sayı tahmini). Girdi sütunları tam olarak şunlar: alan_m2, kat_sayisi, insaat_yili, zemin_sinifi, sehir. Hedef: `toplam_maliyet_TL`.

Kurallar:
- Tüm ön işleme (metin sütunları için OneHotEncoder(handle_unknown="ignore"), sayılar için StandardScaler) bir sklearn Pipeline'ın içinde olsun; model ham X DataFrame'ini doğrudan alabilsin.
- Önce taban_olc ile taban modeli ölç, sonra en az iki farklı adayı cv_olc ile karşılaştır (biri basit, biri daha esnek).
- Hedefin logaritmasını alıp tahmini geri çeviren (TransformedTargetRegressor) bir adayı da dene.
- En iyi adayı çapraz doğrulama sonucuna göre seç, TÜM veriyle fit et ve model_kaydet ile kaydet. `sinirlar` listesine aracın ne zaman yanıltabileceğini anlatan en az iki tam cümle yaz.
- Yasaklı sütunlar (girdi yapma): `proje_no`, `sure_ay`.

Kodu satır satır açıkla ve çalıştırdığımda hangi çıktıyı görmem gerektiğini söyle.
```
