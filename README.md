# Smishing Tespit Sistemi

Türkçe bir SMS'in **tehdit** olup olmadığını tahmin eder ve 0 ile 1 arasında bir skor verir. Tehdit burada iki şeyi kapsar: oltalama (smishing) mesajları ve istenmeyen reklamlar.

```text
                               ┌─ BERTurk ─ CNN ─ BiLSTM ─┐
SMS ─ temizleme ve maskeleme ──┤                          ├─ birleştirme ─ skor ─ eşik ─ TEHDİT / NORMAL
                               └─ 9 sayısal özellik ──────┘
```

## Sonuçlar

6.683 gerçek mesajın her biri, modelin onu eğitimde görmediği bir turda test edildi (5 katlı çapraz doğrulama).

| Model | Doğruluk | Kesinlik | Recall | F1 |
| --- | --- | --- | --- | --- |
| **Asıl model** (BERTurk + CNN-BiLSTM + sayısal özellikler) | %97,7 | %98,8 | %97,0 | %97,9 |
| Karşılaştırma: TF-IDF + lojistik regresyon | %98,0 | %98,8 | %97,6 | %98,2 |

Temiz metinde iki model aynı düzeyde; asıl modelin çok daha basit olan TF-IDF modeline üstünlüğü yok.

Genel recall iyimser bir sayı, çünkü mesaj türlerinin zorluğu çok farklı:

| Mesaj türü | Test edilen | Modelin "tehdit" dediği |
| --- | --- | --- |
| İstenmeyen reklam | 2.415 | %99,3 |
| Oltalama, icra ve hukuk bürosu temalı | 1.002 | %99,4 |
| Oltalama, diğer türler (kargo, banka, ödül, vergi...) | 319 | %71,8 |
| Gerçek kurum bildirimi (yanlış alarm) | 1.063 | %3,6 |
| Günlük sohbet (yanlış alarm) | 1.884 | %0,3 |

**Bozulmuş metin.** Saldırganların filtreyi atlatmak için yaptığı 7 tür metin değişikliği denendi (harf yerine rakam, araya nokta koyma, Kiril harf gibi). Mesajın metni gerçekten bozuldu ve model baştan çalıştırıldı. Ortalama recall %94,3, en zayıf tür %88,2 ile Kiril harf. TF-IDF modelinin ortalaması %95,3.

![Metin bozulduğunda yakalanan tehdit oranı](results/saldiri_recall.png)

**Karar eşiği.** Double Q-Learning ajanı eşiği mesaj akışı sırasında ayarlar. Bu veride sabit eşikten daha iyi sonuç vermedi:

| Eşik | Mesaj başına maliyet | Recall | Yanlış alarm |
| --- | --- | --- | --- |
| Sabit 0,50 | 0,0304 | %96,0 | %1,4 |
| Sabit, doğrulama verisinde seçilen | 0,0300 | %96,2 | %1,5 |
| Double Q-Learning ajanı | 0,0308 | %96,0 | %1,4 |

Maliyet, kaçan tehdide 2, yanlış alarma 1 puan yazar. Ajanın kazandıracağı pay çok az, çünkü skorların çoğu zaten 0'a veya 1'e çok yakın.

Bütün tablolar, güven aralıkları ve ilk sürümde recall'un neden %100 çıktığı: [Smishing_Tespit_Raporu.md](Smishing_Tespit_Raporu.md)

## Çalıştırma

Python 3.12 veya üstü gerekir. BERTurk ilk çalıştırmada indirilir (yaklaşık 450 MB).

```bash
pip install -r requirements.txt
python demo.py                         # menülü deneme ekranı
python demo.py "Kargonuz bekliyor..."  # tek mesaj
python main.py esik rapor              # eşik ajanı ve rapor, hazır skorlarla (yaklaşık 6 dakika)
python main.py                         # her şeyi baştan yapar (GTX 1650 Ti ile yaklaşık 40 dakika)
python -m unittest discover tests      # hızlı testler
```

Windows'ta `baslat.bat` ilk açılışta gerekli paketleri kurar ve deneme ekranını açar. `egitimi_goster.bat` eşik ajanının eğitimini gösterir.

## Nasıl çalışır?

1. **Temizleme.** Görünmez karakterler atılır. Link, telefon, IBAN ve e-posta yerine `<URL>`, `<TELEFON>` gibi işaretler konur; model belirli bir adresi değil, mesajda link olduğunu öğrenir.
2. **Metin kanalı.** BERTurk her kelime parçasını 768 sayılık bir vektöre çevirir (kendi ağırlıkları eğitilmez). CNN kısa kelime kalıplarını, BiLSTM bunların sırasını ve bağlamını öğrenir.
3. **Sayısal kanal.** Uzunluk, kelime sayısı, link ve telefon sayısı, rakam, sembol ve büyük harf oranı, ortalama kelime uzunluğu, "par0la" gibi harfle rakamın karıştığı kelimelerin oranı.
4. **Birleştirme (late fusion).** İki kanalın çıktısı son katmanda birleşir ve skor üretilir.
5. **Karar.** Skor eşiğe ulaşırsa mesaj tehdit sayılır.

Dayanıklılık için her eğitim mesajının bir de bozulmuş kopyası eğitime katılır.

## Veri

| Kaynak | Kopyalar atıldıktan sonra kullanılan |
| --- | --- |
| [TurkishSMSCollection](https://github.com/onrkrsy/TurkishSMS-Collection) (Karasoy ve Ballı, 2021) | 1.884 sohbet mesajı, 2.415 reklam |
| [smishing-tr](https://github.com/esadozkan/smishing-tr) | 1.321 oltalama mesajı, 1.063 gerçek kurum bildirimi |

smishing-tr mesajları Şikayetvar'a yazılan şikayetlerden ayıklanmıştır; bazıları SMS'in tamamı değil bir parçasıdır. Veri CC BY-NC 4.0 lisanslıdır: atıf gerekir, ticari kullanım yasaktır. Bu yüzden depoda yer almaz; `main.py` ilk çalıştırmada indirir ve dosyaların değişmediğini denetler. `models/` içindeki model de bu veriyle eğitildiği için yalnız ticari olmayan kullanım içindir.

## Sınırlar

- **Oltalama türleri dengesiz.** Oltalama mesajlarının %76'sı icra ve hukuk bürosu temalı. Örneği az olan türlerde recall düşük: kargo %69 (52 mesaj), banka %40 (35 mesaj).
- **Yeni kalıplar zor.** Eğitimdekilere benzemeyen oltalama mesajlarında recall %67.
- **Linkli gerçek bildirimler az.** Test verisinde yalnız 15 tane var ve 3'üne yanlış alarm verildi.
- **Ayrı tutulmuş bir son test seti yok.** Ayarlar doğrulama katlarında seçildi, ama geliştirme sırasında test katlarının sonuçları da görüldü. Yeni mesajlarda başarı biraz daha düşük olabilir.
- **Eşik ajanı ideal geri bildirim varsayar.** Her 50 mesajdan sonra doğru etiketleri bildiği kabul edilir; gerçekte kullanıcı bildirimleri eksik ve geç gelir.

## Klasörler

```text
main.py      adımları çalıştırır: veri, egit, karsilastir, final, esik, rapor
demo.py      deneme ekranı
smishing/    kod (bütün ayarlar config.py içinde)
tests/       hızlı testler
data/        TurkishSMSCollection (smishing-tr de buraya indirilir)
models/      eğitilmiş model ve karar eşiği
results/     skorlar, metrics.json ve grafikler
```

## Kaynaklar

- Karasoy, O., Ballı, S. (2021). *Spam SMS Detection for Turkish Language with Deep Text Analysis and Deep Learning Methods*. Arabian Journal for Science and Engineering. [doi.org/10.1007/s13369-021-06187-1](https://doi.org/10.1007/s13369-021-06187-1)
- Esad (2026). *smishing-tr: Türkçe SMS Oltalama Tespiti için Açık Veri Seti ve Model*. Veri: Şikayetvar kullanıcı şikayetleri, CC BY-NC 4.0. [github.com/esadozkan/smishing-tr](https://github.com/esadozkan/smishing-tr)
- BERTurk: [dbmdz/bert-base-turkish-cased](https://huggingface.co/dbmdz/bert-base-turkish-cased)
