# Smishing Tespit Sistemi - Çalışma Mantığı

## Sistem Ne Yapar?

Bu sistem, gelen bir SMS mesajının smishing (SMS oltalama) saldırısı olup olmadığını tespit eder. Normal mesajları güvenli olarak işaretler, spam/smishing mesajlarını yakalar.

## Sistemin Çalışma Adımları

### Adım 1: SMS İki Kanaldan İncelenir

SMS mesajı sisteme girdiğinde iki farklı kanalda aynı anda analiz edilir:

**Kanal 1 - Metin Analizi:** Mesajın içeriği Türkçe BERT modeli (BERTurk) ile vektöre dönüştürülür. Bu vektör üzerinde CNN katmanı "kredi", "kazandiniz", "tıklayın" gibi tehlikeli kelime öbeklerini arar. Ardından BiLSTM katmanı cümlenin bağlamına bakarak mesajın gerçek niyetini anlamaya çalışır. Örneğin "kredi" kelimesi bankadan gelen normal bir mesajda da, dolandırıcı mesajında da geçebilir - BiLSTM bunu ayırt eder.

**Kanal 2 - Sayısal Analiz:** Mesajdan istatistiksel özellikler çıkarılır. Bunlar: mesaj uzunluğu, kelime sayısı, URL olup olmadığı, rakam yoğunluğu, özel karakter sayısı, büyük harf kullanım oranı ve karakter manipülasyonu (parola yerine par0la yazılması gibi). Bu özellikler smishing mesajlarında normal mesajlara göre belirgin şekilde farklıdır.

### Adım 2: İki Kanal Birleştirilir (Late Fusion)

Her iki kanaldan gelen bilgiler birleştirilir. Buna "Late Fusion" (Geç Birleştirme) denir. Amaç, hem metnin anlamsal içeriğini hem de sayısal istatistikleri aynı anda değerlendirmektir.

### Adım 3: Olasılık Skoru Üretilir

Birleştirilen veriler FC (Fully Connected) katmanından geçirilir ve 0 ile 1 arasında bir olasılık skoru üretilir. Örneğin 0.85 skoru, mesajın %85 ihtimalle smishing olduğunu gösterir.

### Adım 4: Dinamik Eşik ile Karar Verilir

Klasik sistemlerde eşik değeri sabittir (0.50). Skor 0.50'den büyükse spam, değilse normal denir.

Bu sistemde ise Q-Learning adlı pekiştirmeli öğrenme algoritması, modelin yaptığı hataları (FP: normal mesaja spam deme, FN: spam mesajı kaçırma) izleyerek eşik değerini otomatik olarak günceller. 

Örneğin sistem çok fazla normal mesajı spam olarak işaretliyorsa (FP yüksekse) eşiği yükseltir. Çok fazla spam kaçırıyorsa (FN yüksekse) eşiği düşürür. Bu sayede değişen saldırı tiplerine adapte olabilir.

### Adım 5: Sonuç Üretilir

Olasılık skoru dinamik eşikle karşılaştırılır:
- Skor >= Eşik ise: SMISHING (🔴)
- Skor < Eşik ise: NORMAL (🟢)

## Neden Dinamik Eşik?

Saldırganlar filtreleri aşmak için mesajları manipüle eder. Örneğin "parola" yerine "par0la" yazarak spam skorunu düşürmeye çalışırlar. Statik 0.50 eşiği bu tür sinsi saldırılara karşı etkisiz kalabilir.

Dinamik eşik ise sistemin hata oranlarına göre kendini ayarlar. FP artıyorsa eşiği yükseltir (daha seçici olur), FN artıyorsa eşiği düşürür (daha hassas olur). Bu sayede saldırganların taktiklerine karşı sürekli adapte olabilen bir savunma mekanizması oluşur.

## Örnek Senaryo

1. SMS: "Hesabınız bloke oldu! Hemen tıklayın: banka.tk"
   - BERT metni anlar, CNN tehlikeli kelimeleri bulur, BiLSTM aciliyet ve tehdit algılar
   - Meta kanal: URL var, özel karakter var, rakam yok
   - Olasılık: 0.92
   - Sonuç: SMISHING

2. SMS: "Akşam toplantıya gelecek misin?"
   - BERT günlük konuşma olduğunu anlar
   - Meta kanal: URL yok, özel karakter az, rakam yok
   - Olasılık: 0.08
   - Sonuç: NORMAL

3. SMS: "Size özel indirim! %50 kupon kazandınız. www.marka.com"
   - BERT pazarlama dili olduğunu anlar
   - Meta kanal: URL var, yüzde işareti var, rakam var
   - Olasılık: 0.62
   - Statik eşik (0.50): SPAM
   - Dinamik eşik (0.55): SPAM (her iki eşik de aynı kararı verir)
   
   Ama sistem çok FP yapıyorsa ve dinamik eşik 0.65'e yükselmişse:
   - Sonuç: NORMAL (pazarlama mesajı spam değil, normal kabul edilir)
