"""Skorlardan metrikleri hesaplar, tabloları yazar ve README grafiklerini çizer. BERT gerekmez."""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import attacks, config as cfg  # noqa: E402
from .pipeline import MODELS, SCORES, save_settings  # noqa: E402
from .threshold import DoubleQAgent, MessageStream, best_fixed_threshold, oracle_thresholds, stream_metrics  # noqa: E402

METRICS = cfg.RESULT_DIR / "metrics.json"
NAMES = {"tfidf": "TF-IDF + lojistik regresyon", "duz": "CNN-BiLSTM (saldırı görmemiş)", "dayanikli": "CNN-BiLSTM (asıl model)"}
ATTACK_NAMES = {"leet": "harf yerine rakam", "ayrac": "harf arasına işaret", "yazim": "yazım hatası", "dolgu": "zararsız cümle ekleme",
                "bosluk": "kelimeyi bölme", "benzer_harf": "Kiril harf", "karisik_harf": "kArIşIk harf"}
SIMILARITY_BANDS = ((0.0, 0.45), (0.45, 0.60), (0.60, 0.81))  # test mesajının eğitimdeki en benzer mesaja benzerliği
BLUE, ORANGE, INK, MUTED, LINE = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"


def _save(**sections):
    metrics = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}
    METRICS.write_text(json.dumps({**metrics, **sections}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _basic(flagged, label):
    tp, fp = int(np.sum(flagged & (label == 1))), int(np.sum(flagged & (label == 0)))
    fn, tn = int(np.sum(~flagged & (label == 1))), int(np.sum(~flagged & (label == 0)))
    return {"accuracy": (tp + tn) / len(label), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def tune_thresholds(n_streams: int = 200):
    """Sabit eşik ve Double Q ajanı doğrulama akışlarında ayarlanır, test akışlarında karşılaştırılır.

    Doğrulama akışlarında yalnız eğitimde örneği olan saldırılar vardır; test akışlarında modelin de
    ajanın da hiç görmediği saldırı türleri de çıkar.
    """
    d, known = np.load(SCORES), 1 + len(attacks.TRAIN_ATTACKS)
    chosen, result = {m: [] for m in MODELS}, {}
    for model in MODELS:
        rows = {"Sabit 0.50": [], "Sabit (doğrulamada seçilen)": [], "Double Q-Learning": [], "Kâhin (üst sınır)": []}
        for k in range(cfg.N_FOLDS):
            v, t = d["fold"] == (k + 1) % cfg.N_FOLDS, d["fold"] == k
            val, test = d[f"val_{model}"][v], d[f"test_{model}"][t]

            def val_stream(seed):
                return MessageStream(val[:, 0], val[:, 1:known], d["label"][v], seed)

            fixed = best_fixed_threshold([val_stream(1_000_000 + s) for s in range(n_streams)])
            chosen[model].append(fixed)
            if model == "tfidf":
                continue
            agent = DoubleQAgent(seed=cfg.SEED + k).fit(val_stream, fixed)
            print(f"  {NAMES[model]}: ajan eğitildi, tur {k + 1}/{cfg.N_FOLDS}", flush=True)
            streams = [MessageStream(test[:, 0], test[:, 1:], d["label"][t], 2_000_000 + s) for s in range(n_streams)]
            used = [agent.run(s, fixed) for s in streams]
            for name, thresholds in zip(rows, ([0.5] * n_streams, [fixed] * n_streams, used, oracle_thresholds(streams))):
                rows[name] += [stream_metrics(s, x) for s, x in zip(streams, thresholds)]
            if model == "dayanikli" and k == 0:
                example = {"wave": [bool(w) for w in streams[-1].wave], "agent": used[-1].tolist(), "fixed": fixed}
        if model == "tfidf":
            continue
        cost = {name: np.array([r["cost"] for r in values]).reshape(cfg.N_FOLDS, n_streams) for name, values in rows.items()}
        gap = (cost["Double Q-Learning"] - cost["Sabit (doğrulamada seçilen)"]).mean(1)
        result[model] = {"tablo": {name: {m: float(np.mean([r[m] for r in values])) for m in values[0]} for name, values in rows.items()},
                         "ajan_eksi_sabit_maliyet_turlar": gap.tolist()}
        print(f"\n{NAMES[model]} | seçilen sabit eşikler: {chosen[model]}\n  {'Eşik':30s} maliyet  recall  yanlış alarm  F1")
        for name, m in result[model]["tablo"].items():
            print(f"  {name:30s} {m['cost']:.4f}   {m['recall']:.4f}  {m['false_alarm']:.4f}        {m['f1']:.4f}")
        print("  ajan - sabit eşik maliyet farkı, her tur:", " ".join(f"{g:+.4f}" for g in gap))
    _save(esik={"secilen": chosen, "sonuc": result, "ornek": example})
    save_settings(threshold=round(float(np.median(chosen["dayanikli"])), 2))


def classification():
    """Ayarlanmış eşikle, her mesajın test katındaki skoruna göre metrikler."""
    d, chosen = np.load(SCORES), json.loads(METRICS.read_text(encoding="utf-8"))["esik"]["secilen"]
    real = d["fold"] >= 0
    label, kind, group = d["label"][real], d["kind"][real], d["group"][real]
    threat = label == 1
    clean, attacked, decisions = {}, {}, {}
    for name in MODELS:
        limit = np.array(chosen[name])[d["fold"][real]]
        decisions[name] = flagged = d[f"test_{name}"][real] >= limit[:, None]
        m = _basic(flagged[:, 0], label)
        for k, key in (("smishing", "recall_smishing"), ("reklam", "recall_reklam"), ("bildirim", "false_alarm_bildirim"), ("sohbet", "false_alarm_sohbet")):
            m[key] = float(flagged[kind == k, 0].mean())
        if name == "dayanikli":
            m["guven_araligi"] = _intervals(flagged[:, 0], label, kind, group)
        category, similarity = d["category"][real], d["similarity"][real]
        m["smishing_turu"] = {str(c): _hits(flagged[:, 0], (kind == "smishing") & (category == c)) for c in np.unique(category[kind == "smishing"])}
        m["egitime_benzerlik"] = {f"{low:.2f}-{high:.2f}": {k: _hits(flagged[:, 0], (kind == k) & (similarity >= low) & (similarity < high))
                                                            for k in ("smishing", "bildirim")} for low, high in SIMILARITY_BANDS}
        clean[name] = m
        a = {x: float(flagged[threat, i].mean()) for i, x in enumerate(attacks.ALL_ATTACKS, 1)}
        scores = d[f"test_{name}"][real]
        changed_normal = ~threat & np.isfinite(scores[:, 1:]).any(1)
        a["ortalama"] = float(np.mean(list(a.values())))
        a["gorulmemis_ortalama"] = float(np.mean([a[x] for x in attacks.UNSEEN_ATTACKS]))
        a["en_kotu"] = float(flagged[threat, 1:].all(1).mean())
        a["en_kotu_smishing"] = float(flagged[kind == "smishing", 1:].all(1).mean())
        a["bozuk_normal_yanlis_alarm"] = float(flagged[changed_normal, 1:].any(1).mean())
        attacked[name] = a
    gaps = {name: _gap(decisions["dayanikli"], decisions[name], label, group) for name in MODELS if name != "dayanikli"}
    _save(temiz=clean, saldiri=attacked, asil_model_farki=gaps)
    return clean, attacked, gaps


def _hits(flagged, rows) -> dict:
    """Seçilen mesajların kaçına "tehdit" dendi?"""
    return {"mesaj": int(rows.sum()), "tehdit_denen": float(flagged[rows].mean()) if rows.any() else None}


def _resampled_sums(group, columns, n=2000):
    """Bootstrap: benzer mesajlar bağımsız sayılmasın diye mesajlar değil gruplar örneklenir."""
    rng, ids = np.random.default_rng(0), np.unique(group)
    counts = np.stack([np.bincount(np.searchsorted(ids, group), c, len(ids)) for c in columns], axis=1)
    return np.stack([counts[rng.integers(len(ids), size=len(ids))].sum(0) for _ in range(n)]).T


def _range95(values) -> list:
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def _intervals(flagged, label, kind, group) -> dict:
    """Metriklerin %95 güven aralıkları."""
    threat, smishing = label == 1, kind == "smishing"
    tp, fn, fp, tn, hit, total = _resampled_sums(group, (flagged & threat, ~flagged & threat, flagged & ~threat, ~flagged & ~threat, flagged & smishing, smishing))
    values = {"accuracy": (tp + tn) / (tp + fn + fp + tn), "precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn), "recall_smishing": hit / total}
    return {k: _range95(v) for k, v in values.items()}


def _gap(a, b, label, group) -> dict:
    """İki modelin aynı mesajlardaki farkı (a - b), %95 güven aralığıyla. Sütun 0 temiz metin, sonrası saldırılar."""
    threat, n_attacks = label == 1, a.shape[1] - 1
    tp_a, tp_b, all_a, all_b, hit_a, hit_b, total = _resampled_sums(group, (
        a[:, 0] & threat, b[:, 0] & threat, a[:, 0], b[:, 0], a[:, 1:].sum(1) * threat, b[:, 1:].sum(1) * threat, threat))
    return {"f1": _range95(2 * tp_a / (all_a + total) - 2 * tp_b / (all_b + total)),
            "saldiri_recall": _range95((hit_a - hit_b) / (total * n_attacks))}


def comparison():
    """Parçaları çıkarılmış modeller (eşik 0.50)."""
    d, path = np.load(SCORES), cfg.RESULT_DIR / "comparison.npz"
    if not path.exists():
        return {}
    real, out = d["fold"] >= 0, {}
    sources = dict(np.load(path)) | {"metin + sayısal (tam model)": d["test_duz"][:, 0]}
    for name, scores in sources.items():
        flagged = scores[real] >= 0.5
        out[name] = _basic(flagged, d["label"][real]) | {"recall_smishing": float(flagged[d["kind"][real] == "smishing"].mean()),
                                                         "false_alarm_bildirim": float(flagged[d["kind"][real] == "bildirim"].mean())}
    _save(karsilastirma=out)
    return out


def _tr(value, digits=0) -> str:
    """Türkçe sayı biçimi: 6.695 ve 97,5"""
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def _axes(size, title):
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=size, dpi=160, facecolor="white")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=14)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    return fig, ax


def charts():
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    m = metrics["temiz"]["dayanikli"]

    fig, ax = _axes((5.2, 4.2), f"Asıl model, {_tr(m['tp'] + m['fn'] + m['fp'] + m['tn'])} test mesajı")
    cells = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    share = cells / cells.sum(1, keepdims=True)
    ax.imshow(share, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef5fe", "#84b9f3", BLUE]), vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(cells):
        ax.text(j, i, f"{_tr(v)}\n%{_tr(share[i, j] * 100, 1)}", ha="center", va="center", fontsize=14, color="white" if share[i, j] > 0.6 else INK)
    ax.set_xticks([0, 1], ["Normal dedi", "Tehdit dedi"], color=INK)
    ax.set_yticks([0, 1], ["Gerçekte\nnormal", "Gerçekte\ntehdit"])
    ax.axhline(0.5, color="white", lw=3)
    ax.axvline(0.5, color="white", lw=3)
    fig.savefig(cfg.RESULT_DIR / "karmasiklik_matrisi.png", bbox_inches="tight")
    plt.close(fig)

    order = list(attacks.TRAIN_ATTACKS) + list(attacks.UNSEEN_ATTACKS)
    fig, ax = _axes((8, 4.6), "Mesaj metni bozulduğunda yakalanan tehdit oranı")
    y = np.arange(len(order), dtype=float)
    y[len(attacks.TRAIN_ATTACKS):] += 0.7
    for name, offset, color, text in (("duz", -0.2, ORANGE, "Saldırı görmemiş model"), ("dayanikli", 0.2, BLUE, "Saldırı örnekleriyle eğitilmiş model")):
        values = [metrics["saldiri"][name][a] * 100 for a in order]
        ax.barh(y + offset, values, height=0.36, color=color, label=text)
        for yi, v in zip(y + offset, values):
            ax.text(v + 0.8, yi, f"%{_tr(v, 1)}", va="center", fontsize=9)
    ax.set_yticks(y, [ATTACK_NAMES[a] for a in order])
    ax.text(0, y[len(attacks.TRAIN_ATTACKS)] - 0.62, "Eğitimde hiç görülmeyen türler", fontsize=9, color=MUTED)
    ax.text(0, -0.62, "Eğitimde örneği olan türler", fontsize=9, color=MUTED)
    ax.set_ylim(y[-1] + 0.6, -0.95)
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 25), [f"%{x}" for x in range(0, 101, 25)])
    ax.grid(axis="x", color=LINE, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=2)
    fig.savefig(cfg.RESULT_DIR / "saldiri_recall.png", bbox_inches="tight")
    plt.close(fig)

    e = metrics["esik"]["ornek"]
    fig, ax = _axes((8, 3.4), "Bir test akışında Double Q-Learning ajanının seçtiği eşik")
    x = np.arange(1, len(e["agent"]) + 1)
    for i in np.flatnonzero(e["wave"]):
        ax.axvspan(i + 0.5, i + 1.5, color="#efefef", lw=0, zorder=0)
    ax.step(x, e["agent"], where="mid", color=BLUE, lw=2)
    ax.axhline(e["fixed"], color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(x[-1] + 0.8, e["fixed"], f"sabit eşik {_tr(e['fixed'], 2)}", va="center", fontsize=9, color=MUTED)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda value, _: _tr(value, 1))
    ax.set_xlim(0.5, x[-1] + 0.5)
    ax.set_xlabel("Pencere (her biri 50 mesaj). Gri bölgeler: saldırı dalgası")
    ax.set_ylabel("Eşik")
    ax.grid(axis="y", color=LINE, lw=0.8)
    ax.set_axisbelow(True)
    fig.savefig(cfg.RESULT_DIR / "esik_akisi.png", bbox_inches="tight")
    plt.close(fig)


def report():
    clean, attacked, gaps = classification()
    print(f"\n{'Temiz test mesajları':34s} doğruluk  kesinlik  recall  F1      smishing recall  kurum bildiriminde yanlış alarm")
    for k, m in clean.items():
        print(f"{NAMES[k]:34s} {m['accuracy']:.4f}    {m['precision']:.4f}    {m['recall']:.4f}  {m['f1']:.4f}  {m['recall_smishing']:.4f}           {m['false_alarm_bildirim']:.4f}")
    print(f"\n{'Metni bozulmuş mesajlarda recall':34s} " + "  ".join(f"{a[:11]:>11s}" for a in (*attacks.ALL_ATTACKS, "ortalama", "en_kotu")))
    for k, a in attacked.items():
        print(f"{NAMES[k]:34s} " + "  ".join(f"{a[x]:11.4f}" for x in (*attacks.ALL_ATTACKS, "ortalama", "en_kotu")))
    for k, m in clean.items():
        types = sorted(m["smishing_turu"].items(), key=lambda t: -t[1]["mesaj"])
        print(f"\n{NAMES[k]}\n  oltalama türüne göre recall: " + ", ".join(f"{c} {v['tehdit_denen']:.3f} (n={v['mesaj']})" for c, v in types))
        for band, v in m["egitime_benzerlik"].items():
            print(f"  eğitime benzerlik {band}: smishing recall {v['smishing']['tehdit_denen']:.3f} (n={v['smishing']['mesaj']}), "
                  f"kurum yanlış alarm {v['bildirim']['tehdit_denen']:.3f} (n={v['bildirim']['mesaj']})")
    for k, g in gaps.items():
        print(f"\nAsıl model - {NAMES[k]} (%95 güven aralığı): F1 {g['f1'][0]:+.4f} ile {g['f1'][1]:+.4f}, "
              f"saldırı altında recall {g['saldiri_recall'][0]:+.4f} ile {g['saldiri_recall'][1]:+.4f}")
    print()
    for k, m in comparison().items():
        print(f"{k:34s} F1 {m['f1']:.4f}  smishing recall {m['recall_smishing']:.4f}  yanlış alarm (kurum) {m['false_alarm_bildirim']:.4f}")
    charts()
