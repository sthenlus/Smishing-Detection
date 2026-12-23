"""SMS deneme ekranı.

python demo.py                         -> menü
python demo.py "Kargonuz bekliyor..."  -> tek mesaj
"""
import sys

from smishing.predict import Detector

EXAMPLES = {
    "Oltalama örnekleri": [
        "Hesabiniz bloke edildi! Hemen tiklayin: http://banka-giris.tk/dogrula",
        "Kargonuz yolda! Takip: http://kargo-takip.xyz/12345",
        "Sifreniz ele gecirildi! http://guvenlik.tk",
        "Bankanizdan kredi onaylandi! www.kredi-onay.ml",
        "Sn. Ali Veli, icra dosyanız işleme alınmıştır. Bilgi için: 0216 000 00 00",
    ],
    "Reklam örnekleri": [
        "TEBRIKLER! 5000 TL kazandiniz. www.kazan.ml",
        "SON FIRSAT! %90 indirim! Tiklayin: bit.ly/indirim",
        "Size ozel kampanya! 100 TL hediye ceki. www.hediye.com",
    ],
    "Normal mesajlar": [
        "Aksam toplantiya gelecek misin?",
        "Anneni ara, seni ariyor.",
        "Yarin sinav var, iyi calismalar!",
        "Marketten ekmek alir misin?",
        "Bugun hava cok guzel, piknik yapalim mi?",
        "Dogum gunun kutlu olsun!",
    ],
    "Kurum bildirimleri (zor normaller)": [
        "Doğrulama kodunuz 482913. Bu kodu kimseyle paylaşmayınız.",
        "Randevunuz 14 Mart saat 10:30 için onaylanmıştır. Gelemeyecekseniz lütfen iptal ediniz.",
        "Kargonuz bugün dağıtıma çıkarılmıştır. Bizi tercih ettiğiniz için teşekkür ederiz.",
        "Faturaniz odendi. Kontrol: fatura-kontrol.com",
    ],
}


def show(detector, messages):
    for message, score in zip(messages, detector.score(messages)):
        verdict = "TEHDİT" if score >= detector.threshold else "NORMAL"
        bar = "#" * round(score * 20)
        percent = f"%{score * 100:.0f}"
        print(f"  {verdict}  {percent:>4} [{bar:<20}] {message[:95]}")


def main():
    print("Model yükleniyor (ilk çalıştırmada BERTurk indirilir, ~450 MB)...")
    detector = Detector()
    print(f"Hazır. Karar eşiği: {detector.threshold:.2f}")
    if len(sys.argv) > 1:
        return show(detector, sys.argv[1:])
    groups = list(EXAMPLES)
    while True:
        print("\n1) SMS yaz")
        for i, name in enumerate(groups, 2):
            print(f"{i}) {name}")
        print("0) Çıkış")
        choice = input("Seçiminiz: ").strip()
        if choice == "0":
            return
        if choice == "1":
            text = input("SMS: ").strip()
            if text:
                show(detector, [text])
        elif choice.isdigit() and 2 <= int(choice) < len(groups) + 2:
            show(detector, EXAMPLES[groups[int(choice) - 2]])
        else:
            print("Geçersiz seçim.")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()
