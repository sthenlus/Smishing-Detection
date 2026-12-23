"""Projenin adımlarını çalıştırır.

python main.py             -> bütün adımlar (GTX 1650 Ti ile yaklaşık 40 dakika)
python main.py esik rapor  -> yalnız eşik ajanı ve rapor (hazır skorlarla yaklaşık 6 dakika, BERT gerekmez)
"""
import sys
import time

STEPS = {
    "veri": "Veri setini hazırlar ve özetini yazar",
    "egit": "5 katlı çapraz doğrulama + metin saldırısı testi",
    "karsilastir": "Modelin parçalarını tek tek çıkarıp karşılaştırır",
    "final": "Demoda kullanılan son modeli eğitir",
    "esik": "Sabit eşiği seçer, Double Q-Learning ajanını eğitir ve sınar",
    "rapor": "Metrikleri ve grafikleri üretir",
}


def main():
    chosen = sys.argv[1:] or list(STEPS)
    unknown = [s for s in chosen if s not in STEPS]
    if unknown:
        print(__doc__ + "\nAdımlar:\n" + "\n".join(f"  {k:12s} {v}" for k, v in STEPS.items()))
        raise SystemExit(f"\nBilinmeyen adım: {', '.join(unknown)}")
    dataset = None
    for step in chosen:
        print(f"\n=== {step}: {STEPS[step]} ===", flush=True)
        start = time.time()
        if step not in ("esik", "rapor") and dataset is None:
            from smishing.data import load_dataset
            dataset = load_dataset()
        if step == "egit":
            from smishing.pipeline import cross_validate
            cross_validate(*dataset)
        elif step == "karsilastir":
            from smishing.pipeline import compare
            compare(*dataset)
        elif step == "final":
            from smishing.pipeline import train_final
            train_final(*dataset)
        elif step == "esik":
            from smishing.report import tune_thresholds
            tune_thresholds()
        elif step == "rapor":
            from smishing.report import report
            report()
        print(f"({(time.time() - start) / 60:.1f} dakika)", flush=True)


if __name__ == "__main__":
    main()
