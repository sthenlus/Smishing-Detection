# Smishing Tespit Sistemi: Proje Raporu

## 1. Özet

Sistem, Türkçe SMS'leri "tehdit" (oltalama mesajı veya istenmeyen reklam) ve "normal" olarak ayırır. Metni BERTurk ve CNN-BiLSTM, sayısal özellikleri ayrı bir kanal inceler; skorun hangi değerden sonra tehdit sayılacağını sabit bir eşik veya Double Q-Learning ajanı belirler.

- 6.683 gerçek mesajda recall **%97,0**, F1 **%97,9**, doğruluk **%97,7**.
- Mesaj metni 7 farklı yolla bozulduğunda ortalama recall **%94,3**.
- Oltalama mesajlarında recall %92,7; ama bu sayıyı icra ve hukuk bürosu temalı mesajlar yükseltiyor. Diğer oltalama türlerinde recall %71,8.
- Basit bir TF-IDF modeli temiz metinde aynı düzeyde, bozuk metinde biraz daha iyi.
- Eşik ajanı bu veride sabit eşikten daha iyi sonuç vermedi.

## 2. İlk sürümde recall neden %100'dü?

İlk sürümün bildirdiği %100 recall, modelin değil deneyin kuruluşunun sonucuydu.

1. **Mesajlar değil, skorlar değiştiriliyordu.** "Saldırı" adımı hiçbir SMS'in metnini bozmuyor, testteki 381 spam mesajından 76'sının skorunu doğrudan 0,40 yapıyordu. Ajan eşiği 0,30'a kadar indirebiliyordu. 0,40 ve altındaki her eşik bu mesajların hepsini yakalar; %100 baştan belliydi.
2. **Ajan, ölçümün yapıldığı test verisinde eğitiliyordu.**
3. **Eğitim ve test aynı mesajları içeriyordu.** 10.251 satırın 5.500'ü, 1.100'er kez kopyalanmış 5 mesajdı. Testteki normal mesajların %71'i eğitimde birebir vardı.
4. **Veri çok kolaydı ve neredeyse hiç oltalama içermiyordu.** Spam örnekleri reklamdı. "90 karakterden uzunsa spam" kuralı tek başına %95,0 doğruluk ve %98,9 recall veriyordu.
5. **CNN ve BiLSTM'in işleyeceği bir dizi yoktu.** BERTurk'ten her mesaj için yalnız tek bir vektör ([CLS]) alınıyordu.

Eski model, metni gerçekten bozulmuş mesajlarda yeniden ölçüldüğünde eşiğin 0,30 veya 0,50 olması sonucu neredeyse değiştirmedi. Raporda yazan "%20 iyileşme" yalnız elle değiştirilen skorlardan geliyordu.

| Konu | İlk sürüm | Bu sürüm |
| --- | --- | --- |
| Veri | 10.251 satır, yarısından fazlası kopya; sohbet ve reklam | 6.838 tekil mesaj; sohbet, reklam, gerçek oltalama ve gerçek kurum bildirimi |
| Eğitim/test ayrımı | Tek bölme, aynı mesajlar iki tarafta | 5 kat, birbirine benzeyen mesajlar hep aynı katta |
| Saldırı testi | Skor elle değiştiriliyor | Metin bozuluyor, model baştan çalışıyor |
| BERTurk çıktısı | Mesaj başına tek vektör | Her kelime parçası için bir vektör |
| Eşik ajanı | Test verisinde eğitiliyor | Doğrulama verisinde eğitiliyor, test verisinde sınanıyor |
| Karşılaştırma | Yok | TF-IDF modeli ve parça çıkarma deneyleri |
| Recall | %100 | %97,0 temiz, %94,3 bozuk metin |

## 3. Veri

| Kaynak | Tür | Etiket | Mesaj |
| --- | --- | --- | --- |
| TurkishSMSCollection | Günlük sohbet | Normal | 1.884 |
| TurkishSMSCollection | Reklam | Tehdit | 2.415 |
| smishing-tr | Kurum bildirimi (banka, kargo, operatör) | Normal | 1.063 |
| smishing-tr | Oltalama | Tehdit | 1.321 |
| **Toplam** | | | **6.683** |

- Aynı mesajın kopyaları ve iki farklı etiketle geçen mesajlar atıldı.
- Tabloya ek olarak 155 mesaj yalnız eğitimde kullanıldı: smishing-tr'nin şablonla ürettiği 150 mesaj ve ilk sürümde elle eklenen 5 mesaj.
- 300 sohbet mesajı veri setinden ayrıldı. "Zararsız cümle ekleme" saldırısında kullanılıyorlar; yarısı eğitim, yarısı test için.
- Her iki kaynakta da hem tehdit hem normal mesaj var. Yani kaynağın yazım biçimi tek başına doğru cevabı vermez.

## 4. Model

1. Link, telefon, IBAN ve e-posta işaretlerle değiştirilir, görünmez karakterler silinir.
2. BERTurk her kelime parçasını 768 sayılık bir vektöre çevirir. BERTurk'ün kendi ağırlıkları eğitilmez.
3. CNN 1, 3 ve 5 parçalık kalıpları, BiLSTM bunların sırasını öğrenir.
4. Mesajdan 9 sayısal özellik çıkarılır ve küçük bir katmandan geçer.
5. İki kanal son katmanda birleşir (late fusion), 0-1 arası skor çıkar.

Ağ 8 tur eğitilir; öğrenme hızı sona doğru sıfıra iner. Asıl model, her eğitim mesajının bozulmuş bir kopyasını da görür.

## 5. Ölçüm yöntemi

- **5 katlı çapraz doğrulama.** Her turda 3 kat eğitim, 1 kat doğrulama, 1 kat test. Her mesaj tam bir kez test edilir.
- **Benzer mesajlar ayrılmaz.** Harf parçalarına göre benzerliği 0,80 ve üstü olan mesajlar aynı katta kalır.
- **Eşik doğrulama katında seçilir**, test katına dokunulmaz. Kaçan tehdit, yanlış alarmdan iki kat pahalı sayılır.
- **Saldırılar metne uygulanır.** 7 türün 4'ünün eğitimde de örneği var; 3'ünü model yalnız testte görür.
- **Güven aralıkları** benzer mesaj grupları üzerinden 2.000 bootstrap örneklemiyle hesaplandı.
- **Sızıntı kontrolü.** Hiçbir test mesajının, o turda eğitimde kullanılan bir mesaja benzerliği 0,80'e ulaşmıyor.

## 6. Sonuçlar

### 6.1 Temiz mesajlar

| Model | Doğruluk | Kesinlik | Recall | F1 | Oltalama recall |
| --- | --- | --- | --- | --- | --- |
| **Asıl model** | %97,7 | %98,8 | %97,0 | %97,9 | %92,7 |
| *%95 güven aralığı* | %97,2 - %98,1 | %98,4 - %99,2 | %96,3 - %97,7 | %97,4 - %98,3 | %89,2 - %95,2 |
| Saldırı örneği görmemiş model | %97,5 | %98,8 | %96,8 | %97,8 | %92,1 |
| TF-IDF + lojistik regresyon | %98,0 | %98,8 | %97,6 | %98,2 | %93,7 |

Asıl model ile TF-IDF arasındaki F1 farkının güven aralığı -0,62 ile +0,04 puan. Aralık sıfırı içerdiği için iki modelden birinin daha iyi olduğu söylenemez.

![Karmaşıklık matrisi](results/karmasiklik_matrisi.png)

### 6.2 Oltalama türüne göre

| Tür (smishing-tr'nin kendi etiketi) | Mesaj | Asıl model recall | TF-IDF recall |
| --- | --- | --- | --- |
| İcra, dava, hukuk bürosu | 1.002 | %99 | %99 |
| Diğer | 198 | %83 | %85 |
| Kargo | 52 | %69 | %67 |
| Banka | 35 | %40 | %51 |
| Ödül, çekiliş | 18 | %39 | %78 |
| Vergi | 10 | %50 | %50 |
| Fatura | 5 | %40 | %60 |
| e-Devlet | 1 | %100 | %100 |

Hukuk dışındaki 319 mesajın tamamında recall %71,8. Mesaj sayısı 50'nin altında olan satırlar yalnız fikir verir.

### 6.3 Eğitimdeki mesajlara benzerliğe göre (asıl model)

| Eğitimdeki en benzer mesaja benzerlik | Oltalama recall | Kurum bildiriminde yanlış alarm |
| --- | --- | --- |
| 0,00 - 0,45 (yeni kalıp) | %66,9 (181 mesaj) | %5,0 (424 mesaj) |
| 0,45 - 0,60 | %95,4 (351 mesaj) | %3,7 (296 mesaj) |
| 0,60 - 0,80 (bilinen kalıp) | %97,5 (789 mesaj) | %1,7 (343 mesaj) |

Bilinen kalıplarda model çok başarılı, gerçekten yeni kalıplarda belirgin biçimde zayıf.

### 6.4 Bozulmuş metin (recall)

| Saldırı | Eğitimde örneği var mı? | Asıl model | Saldırı görmemiş model | TF-IDF |
| --- | --- | --- | --- | --- |
| Harf yerine rakam (par0la) | Evet | %94,8 | %97,2 | %95,8 |
| Harf arasına işaret (k.r.e.d.i) | Evet | %95,2 | %91,6 | %96,1 |
| Yazım hatası | Evet | %95,5 | %94,9 | %95,9 |
| Araya zararsız cümle ekleme | Evet | %96,0 | %82,8 | %90,6 |
| Kelimeyi bölme (kre di) | Hayır | %95,0 | %93,0 | %96,1 |
| Görünüşü aynı Kiril harf | Hayır | %88,2 | %95,1 | %95,2 |
| kArIşIk harf | Hayır | %95,3 | %94,2 | %97,5 |
| **Ortalama** | | **%94,3** | %92,7 | %95,3 |
| 7 saldırının hepsinde yakalanan | | %82,2 | %78,5 | %88,8 |
| *Yazısı bozuk normal mesajda yanlış alarm* | | %2,7 | %6,5 | %1,4 |

- **Saldırı örnekleriyle eğitmenin etkisi.** Ortalama recall +0,7 ile +2,6 puan arttı (%95 güven aralığı), ama her türde değil: en çok zararsız cümle eklemede işe yaradı, harf yerine rakam ve Kiril harfte recall düştü. İkinci fayda yanlış alarmda: saldırı görmemiş model, yazısı bozuk normal mesajlara iki kattan fazla yanlış alarm veriyor.
- **TF-IDF bozuk metinde daha iyi.** Aynı örneklerle eğitildi; asıl modelin recall farkı ona göre -1,5 ile -0,6 puan.

![Metin bozulduğunda yakalanan tehdit oranı](results/saldiri_recall.png)

### 6.5 Modelin parçaları ne katıyor?

Saldırı örneği olmadan, eşik 0,50 ile:

| Model | F1 | Oltalama recall | Kurum bildiriminde yanlış alarm |
| --- | --- | --- | --- |
| Yalnız sayısal özellikler | %88,2 | %51,1 | %9,8 |
| Mesaj başına tek vektör + sayısal (ilk sürümdeki yaklaşım) | %95,2 | %85,5 | %11,5 |
| Yalnız metin | %97,8 | %91,4 | %2,8 |
| Metin + sayısal (tam model) | %97,9 | %91,6 | %2,5 |

Asıl kazanç, BERTurk'ün bütün kelime parçalarını kullanmaktan geliyor. Sayısal özelliklerin metne eklenmesi sonucu neredeyse değiştirmiyor.

### 6.6 Karar eşiği

Test mesajlarından, içinde saldırı dalgaları olan akışlar üretildi (her akışta 50 mesajlık 60 pencere, mesajların dörtte biri tehdit). Ajan bir pencerenin hatalarına bakıp sonraki pencerenin eşiğini ayarlar.

| Eşik | Mesaj başına maliyet | Recall | Yanlış alarm |
| --- | --- | --- | --- |
| Sabit 0,50 | 0,0304 | %96,0 | %1,4 |
| Sabit, doğrulama verisinde seçilen | 0,0300 | %96,2 | %1,5 |
| Double Q-Learning ajanı | 0,0308 | %96,0 | %1,4 |
| Kâhin: dalgaları önceden bilir (üst sınır) | 0,0280 | %96,1 | %1,2 |

Ajan sabit eşiği geçemedi. Bunun nedeni kodun hatalı olması değil, kazanılacak payın küçük olması: temiz mesajların yalnız %2'sinin skoru 0,1 ile 0,9 arasında, geri kalanında eşiği oynatmak kararı değiştirmiyor. Saldırıların skorları belirgin düşürdüğü yapay bir akışta aynı ajan maliyeti sabit eşiğe göre %8-10 azaltıyor (`tests/test_core.py`).

![Bir akışta ajanın seçtiği eşik](results/esik_akisi.png)

## 7. Sınırlar ve sonraki adımlar

- **Daha çeşitli oltalama verisi.** En büyük eksik bu. Banka, kargo ve ödül temalı örnekler az; ayrıca smishing-tr mesajları şikayet metinlerinden ayıklandığı için bazıları SMS'in yalnız bir parçası.
- **Linkli gerçek bildirimler.** Test verisinde yalnız 15 tane var ve 3'üne yanlış alarm verildi.
- **Kiril harf.** Görünüşü aynı olan harfleri Latin karşılığına çeviren bir temizlik adımı bu açığı kapatabilir.
- **BERTurk'ün son katmanlarını da eğitmek.** Bu sürümde denenmedi; TF-IDF'i geçmek için ilk denenecek şey.
- **Dokunulmamış bir son test seti.** Ayarlar doğrulama katlarında seçildi, ama geliştirme sırasında test katlarının sonuçları da görüldü. Yeni mesajlarda başarı biraz daha düşük olabilir.
- **Eşik ajanı ideal geri bildirim varsayar.** Her pencereden sonra bütün doğru etiketleri bildiği kabul edilir; gerçekte kullanıcı bildirimleri eksik ve geç gelir.
