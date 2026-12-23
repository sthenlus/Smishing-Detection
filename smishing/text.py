"""Metin temizleme, maskeleme ve sayısal (meta) özellikler.

smishing-tr veri setinde link, telefon ve isimler maskeli gelir (<URL>, <TELEFON>, <AD>).
Model maskeyi değil mesajı öğrensin diye bütün kaynaklar ve demoya yazılan mesajlar aynı işlemden geçer.
"""
import re
import unicodedata

import numpy as np

_LETTER = "A-Za-zÇĞİÖŞÜçğıöşüÂâÎîÛû"
_UPPER, _LOWER = "A-ZÇĞİÖŞÜ", "a-zçğıöşüâîû"
_TLD = r"(?:com|net|org|info|biz|xyz|top|site|online|link|live|club|shop|store|cloud|icu|vip|me|co|io|ly|gl|gy|im|tk|ml|ga|cf|gq|tr)"

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_URL = re.compile(rf"(?:https?\s*:\s*/\s*/\s*|www\.)[^\s<>\"']+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.{_TLD}\b(?:/[^\s<>\"']*)?", re.I)
_IBAN = re.compile(r"\bTR\s?\d{2}(?:\s?\d{4}){5}\s?\d{2}\b", re.I)
_PHONE = re.compile(
    r"(?<![\w<])(?:\+?90[\s-]?)?\(?0?[2-5]\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)"
    r"|(?<![\w<])0?(?:850|444)[\s-]?\d{1,3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)"
)
# "Sn. Ahmet Yılmaz" -> "Sn." (hitaptan sonra gelen ama isim olmayan kelimelere dokunmaz)
_NOT_NAME = r"(?!(?i:m[uü][sş]teri|abone|[uü]ye|veli|yolcu|kat|ceza|dosya|evrak|icra|dava|borç|borc|vergi|yasal|karar|kargo|g[oö]nderi|soru[sş]tur|uzla[sş]|birim|hakk|ad[ıi]n|taraf|mahkeme|savc|avukat|e-?teb))"
_TITLE_NAME = re.compile(rf"\b(Sayın|Sayin|SAYIN|Sn|SN|sn)\b(\.?),?\s+(?:{_NOT_NAME}(?:[{_UPPER}][{_LOWER}]+|[{_UPPER}]\.)[\s.]*){{1,3}}")
_INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Görünmez karakterleri atar; link, telefon, IBAN ve e-postayı maskeler, hitap sonrası ismi siler."""
    text = _INVISIBLE.sub("", unicodedata.normalize("NFKC", str(text)))
    text = _EMAIL.sub(" <EPOSTA> ", text)
    text = _URL.sub(" <URL> ", text)
    text = _IBAN.sub(" <IBAN> ", text)
    text = _PHONE.sub(" <TELEFON> ", text)
    text = _TITLE_NAME.sub(r"\1\2 ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return _SPACES.sub(" ", text).strip()


# smishing-tr'ye özgü izler: site telefonların sonunu, isimleri yıldızlıyor ("0216908****", "Akm** h. B");
# şikayet yazanlar da isim yerine "C... C..." veya "…" koyuyor. Bunlar gerçek SMS'te yoktur.
_STARRED_PHONE = re.compile(r"(?<![\w<])(?:\+?90\s?)?0?\s?\d[\d\s-]{1,12}\*[\d\s*]*")
_STARRED_WORD = re.compile(rf"[{_LETTER}]*\*+[{_LETTER}]*")
_ELLIPSIS = re.compile(rf"(?:\b[{_LETTER}]\s?)?(?:…|\.{{2,}})+\.?")


def clean_scraping_marks(text: str) -> str:
    """smishing-tr mesajlarındaki <AD>, yıldız ve üç nokta izlerini siler."""
    text = _STARRED_PHONE.sub(" <TELEFON> ", text)
    text = text.replace("<AD>", " ").replace("<TCKN>", " ")
    text = _STARRED_WORD.sub(" ", text)
    return _ELLIPSIS.sub(" ", text)


META_FEATURES = ["length", "word_count", "url_count", "phone_count", "digit_ratio", "symbol_ratio", "upper_ratio", "avg_word_len", "mixed_words"]
_MASK = re.compile(r"<(?:URL|TELEFON|IBAN|EPOSTA)>")
_MIXED = re.compile(rf"[{_LETTER}]\d|\d[{_LETTER}]")


def meta_features(text: str) -> np.ndarray:
    """normalize() edilmiş metinden sayısal özellikler çıkarır (2. kanal)."""
    plain = _MASK.sub(" ", text)
    words, size = plain.split(), max(len(plain.strip()), 1)
    return np.array([
        np.log1p(len(plain.strip())),
        np.log1p(len(words)),
        text.count("<URL>"),
        text.count("<TELEFON>"),
        sum(c.isdigit() for c in plain) / size,
        sum(not c.isalnum() and not c.isspace() for c in plain) / size,
        sum(c.isupper() for c in plain) / size,
        float(np.mean([len(w) for w in words])) if words else 0.0,
        sum(bool(_MIXED.search(w)) for w in words) / max(len(words), 1),
    ], dtype=np.float32)
