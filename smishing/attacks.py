"""Filtreyi atlatmaya çalışan bir saldırganın yapacağı METİN değişiklikleri.

Skorlara dokunulmaz: mesaj bozulur, BERTurk'ten yeniden geçirilir ve model yeni metni puanlar.
Link ve telefon maskelerine dokunulmaz, çünkü kurbanın onları kullanabilmesi gerekir.
"""
import random

_LEET = {"a": "4", "e": "3", "i": "1", "ı": "1", "o": "0", "s": "5", "A": "4", "E": "3", "I": "1", "İ": "1", "O": "0", "S": "5"}
_LOOKALIKE = dict(zip("aceopxyiABCEHIKMOPTXY", "асеорхуіАВСЕНІКМОРТХУ"))  # Latin -> Kiril


def _leet(word, rng):
    return "".join(_LEET[c] if c in _LEET and rng.random() < 0.6 else c for c in word)


def _separator(word, rng):
    mark = rng.choice(".-_*")
    if len(word) <= 6:
        return mark.join(word)
    cut = rng.randint(2, len(word) - 2)
    return word[:cut] + mark + word[cut:]


def _typo(word, rng):
    i = rng.randint(1, len(word) - 2)
    return rng.choice([word[:i] + word[i + 1:],                       # harf düşürme
                       word[:i] + word[i] + word[i:],                 # harf tekrarı
                       word[:i] + word[i + 1] + word[i] + word[i + 2:]])  # yer değiştirme


def _spacing(word, rng):
    if len(word) <= 6:
        return " ".join(word)
    cut = rng.randint(2, len(word) - 2)
    return word[:cut] + " " + word[cut:]


def _lookalike(word, rng):
    return "".join(_LOOKALIKE.get(c, c) for c in word)


def _mixed_case(word, rng):
    return "".join(c.upper() if i % 2 else c.lower() for i, c in enumerate(word))


_WORD_ATTACKS = {"leet": _leet, "ayrac": _separator, "yazim": _typo, "bosluk": _spacing, "benzer_harf": _lookalike, "karisik_harf": _mixed_case}
TRAIN_ATTACKS = ("leet", "ayrac", "yazim", "dolgu")          # eğitimde de kullanılan türler
UNSEEN_ATTACKS = ("bosluk", "benzer_harf", "karisik_harf")   # modelin yalnız testte gördüğü türler
ALL_ATTACKS = TRAIN_ATTACKS + UNSEEN_ATTACKS


def attack(text: str, kind: str, seed, padding=(), strength: float = 0.5) -> str:
    """Mesajı `kind` türü saldırıyla bozar. strength: 4+ harfli kelimelerin bozulma olasılığı."""
    rng = random.Random(f"{seed}|{kind}|{text}")
    if kind == "dolgu":  # araya zararsız sohbet cümleleri koyar
        return f"{rng.choice(padding)} {text} {rng.choice(padding)}"
    change = _WORD_ATTACKS[kind]
    words = [change(w, rng) if len(w) >= 4 and not w.startswith("<") and rng.random() < strength else w for w in text.split()]
    return " ".join(words)
