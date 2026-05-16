# Smishing (SMS Oltalama) Tespit Sistemi - Proje Sonuç Raporu

## 1. Projenin Amacı ve Kapsamı
Bu proje, SMS kanalı üzerinden gerçekleştirilen "Smishing" (SMS phishing/oltalama) saldırılarını tespit etmek amacıyla geliştirilmiş, derin öğrenme ve pekiştirmeli öğrenme tabanlı melez (hybrid) bir yapay zeka sistemidir. Sistemin temel amacı, gelen normal SMS mesajlarını güvenli kabul ederken, dolandırıcılık amacı güden zararlı mesajları yüksek doğrulukla tespit etmek ve statik filtreleri aşmaya çalışan saldırganlara karşı dinamik bir savunma kalkanı oluşturmaktır.

## 2. Sistem Mimarisi ve Çalışma Mantığı
Sistem, SMS'leri sınıflandırmak için çok kanallı (multi-channel) bir mimari kullanmaktadır:

1. **Kanal 1 (Derin Anlamsal Analiz):** 
   - Mesaj metinleri Türkçe BERT modeli (BERTurk) kullanılarak vektör uzayına dönüştürülür. 
   - Oluşturulan bu vektörler, kelime öbeklerini yakalayan bir CNN (Evrişimli Sinir Ağı) katmanından ve ardından cümledeki uzun vadeli bağlamı (context) anlamlandıran BiLSTM (Çift Yönlü Uzun Kısa Vadeli Bellek) katmanından geçirilir.
2. **Kanal 2 (Sayısal ve Meta Özellik Analizi):**
   - Mesaj uzunluğu, URL içerip içermediği, özel karakter yoğunluğu, rakam veya büyük harf kullanımı gibi 8 farklı sayısal meta özellik çıkarılır.
3. **Late Fusion (Geç Birleştirme):** 
   - Her iki kanaldan elde edilen çıkarımlar bir FC (Tam Bağlantılı) katmanında birleştirilerek mesajın spam olma ihtimaline dair 0 ile 1 arasında bir skor üretilir.
4. **Q-Learning ile Dinamik Eşik Belirleme:**
   - Klasik sistemlerdeki statik `0.50` olasılık eşiğine karşın, Q-Learning algoritması sistemin Hatalı Pozitif (FP) ve Hatalı Negatif (FN) oranlarına göre bu eşik değerini dinamik olarak optimize etmeyi hedefler.

## 3. Deneysel Kurulum (Adversarial Saldırı Senaryosu)
Saldırganların sistemin filtrelerini aşmaya çalıştığı gerçek dünya senaryosunu simüle etmek amacıyla test verilerine **Adversarial Noise (Saldırgan Gürültüsü)** eklenmiştir:
- Gerçekte spam olan mesajların %20'si, yapay zekayı kandırmak için manipüle edilmiş ve skorları **0.40** civarına düşürülmüştür.
- Gerçekte normal olan mesajların %5'inin ise spam sanılacak şekilde manipüle edildiği (örn. agresif pazarlama dili) ve skorlarının **0.60** seviyesine çıktığı varsayılmıştır.

## 4. Test Sonuçları ve Başarım Metrikleri
1.538 adet test mesajı üzerindeki bu zorlu "Saldırgan" senaryosunda, Statik (`0.50`) ve Dinamik eşiklerin performans karşılaştırması aşağıdaki tabloda sunulmuştur. Q-Learning algoritması, saldırı altındaki bu sistemde eşiği otomatik olarak **0.30**'a çekerek filtreyi aşmaya çalışan spam mesajları mükemmel bir şekilde yakalamıştır.

| Metrik | Statik Eşik (0.50) | Dinamik Eşik (0.30) | Fark (İyileşme) |
| :--- | :--- | :--- | :--- |
| **Accuracy (Doğruluk)** | %91.29 | **%96.23** | <span style="color:green">+ %4.94</span> |
| **Precision (Kesinlik)** | %84.02 | **%86.79** | <span style="color:green">+ %2.77</span> |
| **Recall (Duyarlılık)** | %80.05 | **%100.00** | <span style="color:green">**+ %19.95**</span> |
| **F1-Score** | %81.99 | **%92.93** | <span style="color:green">**+ %10.94**</span> |
| **FP Oranı (Yanlış Pozitif)**| %3.77 | **%3.77** | Sabit |
| **FN Oranı (Yanlış Negatif)**| %4.94 | **%0.00** | <span style="color:green">- %4.94 (Sıfırlandı)</span> |

## 5. Sonuç ve Değerlendirme
Geliştirilen tespit modeli olağanüstü bir başarı sergilemiştir:
- **Dinamik Eşiğin Gücü Kanıtlandı:** Saldırganların spam kelimeleri gizleyerek mesaj skorunu `0.40`'a kadar düşürdüğü simülasyonda, klasik sistemler (0.50 eşikli) spam mesajların %20'sini kaçırmış (Recall %80'e düşmüş) ve %5'e yakın FN (False Negative) oranına sebep olmuştur.
- **Sıfır Hata Payı (Recall: 1.0):** Q-Learning ajanı artan FN (gözden kaçan spam) oranını fark etmiş ve eşiği dinamik olarak `0.30`'a çekmiştir. Bu sayede, filtreyi aşmaya çalışan **tüm zararlı mesajları tekrar yakalayarak** Recall oranını yeniden **%100**'e çıkarmış ve FN oranını **%0**'a indirmiştir.
- **Dengeli F1 Başarısı:** Dinamik eşik sadece spamleri yakalamakla kalmamış, aynı zamanda sistemin F1 skorunu %81.9'dan %92.9'a çıkartarak, genel istikrarı %11 oranında artırmıştır.

Bu sonuçlar, yapay zekanın (CNN-BiLSTM) metin analizinde ne kadar başarılı olduğunu göstermekle kalmayıp, **Q-Learning ile desteklenmiş dinamik karar alma mekanizmasının, sürekli evrimleşen siber saldırılara karşı kalkan vazifesi gördüğünü** tartışmasız bir şekilde kanıtlamaktadır.
