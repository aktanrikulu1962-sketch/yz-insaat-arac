# Bina Hasar Seviyesi Tahmini — Eğitim Yönergesi

Yapı bilgisi, deprem ve çatlak yoğunluğuna göre hasar seviyesi (Hasarsız … Yıkık).

## 1. Ne yapacaksınız?



`modules/hasar/train.py` dosyasını yazıp çalıştırarak `modules/hasar/model/` klasöründe iki dosya üreteceksiniz: `model.joblib` (eğitilmiş model) ve `meta.json` (modelin kimliği ve başarısı). Streamlit uygulaması bu iki dosyayı okuyup formu kendisi kurar; arayüz kodu yazmanız gerekmez.

Örnek olarak `modules/enerji/train.py` dosyasına bakın; `modules/hasar/train.py` içindeki üç TODO'yu doldurmanız yeterlidir.

## 2. Veri

Dosya: `modules/hasar/data/hasar_egitim.csv` (400 satır). Bu dosya **VeriPaketi_<öğrenci numaranız>** ile size verilir ve SİZE ÖZELDİR; her öğrencinin verisi farklıdır. Paketi depoya kopyalamadıysanız README adım 2'ye bakın. Test verisi sizde yoktur; modeliniz, sizde olmayan ve hocaya ait gizli bir test verisiyle ölçülür. Başka birinin veri dosyasını ya da model dosyasını kullanırsanız test betiği bunu `[HATA]` olarak gösterir; dosyaların içeriğini değiştirmeyin.

| Sütun | Tür | Rol |
|---|---|---|
| `bina_no` | kimlik | Kullanmayın |
| `yapi_turu` | metin | Girdi |
| `kat_sayisi` | sayı | Girdi |
| `insaat_yili` | sayı | Girdi |
| `deprem_bolgesi` | metin | Girdi |
| `pga_g` | sayı | Girdi — deprem yer ivmesi (g) |
| `catl_yogunluk` | sayı (0–1) | Girdi — fotoğraftan ölçülen çatlak yoğunluğu (Hafta 6 aracı) |
| `deformasyon_yuzde` | sayı | Girdi — yapısal deformasyon (%) |
| `doseme_hasari` | 0/1 | Girdi |
| `kolon_hasari` | 0/1 | Girdi |
| `hasar_seviyesi` | 0–4 | HEDEF |
| `hasar_etiketi` | metin | KULLANMAYIN — hedefin metin hâli |

## 3. Sözleşme (değiştirilemez)

- Görev: sınıflandırma. Hedef: `hasar_seviyesi`. Sınıflar: 0 = Hasarsız; 1 = Hafif; 2 = Orta; 3 = Ağır; 4 = Yıkık.
- Girdiler, bu sırayla: `yapi_turu`, `kat_sayisi`, `insaat_yili`, `deprem_bolgesi`, `pga_g`, `catl_yogunluk`, `deformasyon_yuzde`, `doseme_hasari`, `kolon_hasari`.
- Model, bu sütunları ham hâliyle (metinler metin olarak) içeren bir tabloyu doğrudan kabul eden **tek bir sklearn Pipeline** olmalıdır. Ön işleme Pipeline'ın içinde olmalıdır.
- Çapraz doğrulama: `StratifiedKFold(5, shuffle=True, random_state=42)`; `cv_olc` bunu sizin yerinize yapar.
- Kullanılan ölçütler: `accuracy` (doğru sınıflama oranı) ve `bir_sinif_dogrulugu` (en fazla bir sınıf hata payıyla doğru oran).

## 4. Adımlar

1. `veri_yukle("hasar")` ile X, y ve gruplar alınır.
2. Ön işleme (`OneHotEncoder`, `StandardScaler`) ve Pipeline kurulur.
3. `taban_olc` ile hiçbir şey öğrenmeyen taban model ölçülür.
4. En az iki aday model `cv_olc` ile karşılaştırılır (biri basit, biri daha esnek).
5. En iyisi seçilir, **tüm veriyle** fit edilir.
6. `model_kaydet` ile kaydedilir; `sinirlar` bölümüne aracın ne zaman yanıltacağı yazılır.
7. `python tools/test_modul.py hasar` çalıştırılır; tüm kontroller `[ok]` olmalıdır.
8. Depoya yüklenir (`git add`, `git commit`, `git push`), Streamlit sayfasında bir tahmin denenir.

## 5. İpuçları

- Sınıflar sıralıdır (0 Hasarsız … 4 Yıkık) ve dengesizdir (en çok Hasarsız, en az Yıkık). Yalnızca doğruluğa bakmayın; hataların hangi sınıflara düştüğüne de bakın: iyi bir model komşu sınıfı karıştırır, uzak sınıfı değil.
- Lojistik regresyon ve Rastgele Orman bu veride birbirine yakın sonuç verir; sonuç yakınsa yorumlanabilir olanı tercih edebilirsiniz.

## 6. Tuzaklar

- `hasar_etiketi` hedefin metin karşılığıdır; girdi yaparsanız model bire bir kopyalar.
- Test seti de eğitim gibi dengesizdir; hep 'Hasarsız' diyen model bile %35 doğruluk alır. Bu yüzden taban modelle karşılaştırma zorunludur.

## 7. Başarı ölçütü

Test betiği, sizde olmayan gizli test verisiyle modelinizi ölçer.

| Ölçüt | Geçer | Ek puan hedefi |
|---|---|---|
| Gizli test doğruluk | ≥ 0.75 | ≥ 0.84 |

`python tools/test_modul.py hasar` komutu eşikleri ve kontrolleri size gösterir; gizli test sonucunu yalnızca öğretim üyesi görür. Kontrollerden biri `[HATA]` verirse (örneğin farklı scikit-learn sürümü) modül geçmez, çünkü uygulamada çalışmaz.

## 8. Raporda bu modül için isteyeceğimiz bilgiler

1. Hangi algoritmaları denediniz ve neden bunu seçtiniz?
2. Çapraz doğrulama ve taban model sonuçları (`meta.json` içindeki sayılar).
3. Modeliniz hangi durumlarda yanılır? (`sinirlar` bölümüyle tutarlı olsun.)
4. Yapay zekâ asistanından aldığınız en önemli yardım ve onu düzeltmeniz gereken bir hata.

Kodun içeriğini açıklamanız gerekmez; modelin doğru ve tutarlı çalışması ve raporunuz değerlendirilir.

## 9. Yapay zekâ asistanına verebileceğiniz hazır istem

Aşağıdaki metni bir yapay zekâ asistanına yapıştırıp çıktısını `modules/hasar/train.py` içine uygulayabilirsiniz. Asistanın yazdığı kodu çalıştırmadan önce okuyun; yasaklı sütunları kullanıp kullanmadığına bakın.

```text
Bir Python projesinde `modules/hasar/train.py` dosyasını tamamlamama yardım et.

Bağlam: Depoda `core/yardimci.py` içinde şu hazır işlevler var: `veri_yukle(modul)` (X, y, gruplar döndürür), `cv_olc(modul, model, X, y, gruplar)`, `taban_olc(modul, X, y, gruplar)` ve `model_kaydet(modul, model, X, y, cv, taban, algoritma, parametreler, sinirlar)`. Çalışan bir örnek `modules/enerji/train.py` içindedir; aynı yapıyı izle.

Görev: `hasar` modülü için sınıflandırma. Girdi sütunları tam olarak şunlar: yapi_turu, kat_sayisi, insaat_yili, deprem_bolgesi, pga_g, catl_yogunluk, deformasyon_yuzde, doseme_hasari, kolon_hasari. Hedef: `hasar_seviyesi`.

Kurallar:
- Tüm ön işleme (metin sütunları için OneHotEncoder(handle_unknown="ignore"), sayılar için StandardScaler) bir sklearn Pipeline'ın içinde olsun; model ham X DataFrame'ini doğrudan alabilsin.
- Önce taban_olc ile taban modeli ölç, sonra en az iki farklı adayı cv_olc ile karşılaştır (biri basit, biri daha esnek).
- Lojistik regresyon ve Rastgele Orman gibi iki sınıflandırıcıyı karşılaştır.
- En iyi adayı çapraz doğrulama sonucuna göre seç, TÜM veriyle fit et ve model_kaydet ile kaydet. `sinirlar` listesine aracın ne zaman yanıltabileceğini anlatan en az iki tam cümle yaz.
- Yasaklı sütunlar (girdi yapma): `bina_no`, `hasar_etiketi`.

Kodu satır satır açıkla ve çalıştırdığımda hangi çıktıyı görmem gerektiğini söyle.
```
