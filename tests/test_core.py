"""Hızlı testler: python -m unittest discover tests   (BERT veya internet gerekmez)"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smishing import attacks, config as cfg, threshold  # noqa: E402
from smishing.data import similarity_groups, template  # noqa: E402
from smishing.model import SmishingNet  # noqa: E402
from smishing.text import META_FEATURES, clean_scraping_marks, meta_features, normalize  # noqa: E402


class TextTest(unittest.TestCase):
    def test_masks(self):
        self.assertEqual(normalize("Takip: http://kargo.xyz/1"), "Takip: <URL>")
        self.assertEqual(normalize("Kontrol: fatura-kontrol.com"), "Kontrol: <URL>")
        self.assertEqual(normalize("arayın 0216 908 01 23"), "arayın <TELEFON>")

    def test_name_after_title_is_removed_but_content_stays(self):
        self.assertEqual(normalize("Sn. Ayşe Kaya Ceza dosyanız"), "Sn. Ceza dosyanız")
        self.assertEqual(normalize("SN MUSTERIMIZ KAMPANYA"), "SN MUSTERIMIZ KAMPANYA")

    def test_invisible_characters(self):
        self.assertEqual(normalize("g\u200bü\u200bvenlik"), "güvenlik")

    def test_scraping_marks(self):
        self.assertEqual(normalize(clean_scraping_marks("Sn. <AD> arayın 0216908****")), "Sn. arayın <TELEFON>")

    def test_meta_features_are_finite(self):
        for text in ("", "<URL>", "k", "Kampanya! %50 <URL>"):
            self.assertTrue(np.isfinite(meta_features(text)).all())


class DataTest(unittest.TestCase):
    def test_template_ignores_numbers_and_masks(self):
        self.assertEqual(template("Kargonuz 123 <URL>"), template("KARGONUZ 98765!"))

    def test_similar_messages_share_a_group(self):
        g = similarity_groups(["dosyaniz isleme alinmistir arayin", "dosyaniz isleme alinmistir arayiniz", "aksam gelir misin"], 0.8)
        self.assertEqual(g[0], g[1])
        self.assertNotEqual(g[0], g[2])


class AttackTest(unittest.TestCase):
    MESSAGE = "Sn. müşterimiz, icra dosyanız işleme alınmıştır. Ödeme için <URL> veya <TELEFON>"

    def test_text_changes_but_link_and_phone_survive(self):
        for kind in attacks.ALL_ATTACKS:
            changed = attacks.attack(self.MESSAGE, kind, 0, ["Akşam geliyor musun?"], strength=1.0)
            self.assertNotEqual(changed, self.MESSAGE, kind)
            self.assertIn("<URL>", changed)
            self.assertIn("<TELEFON>", changed)

    def test_same_seed_same_result(self):
        self.assertEqual(attacks.attack(self.MESSAGE, "leet", 1), attacks.attack(self.MESSAGE, "leet", 1))


class ModelTest(unittest.TestCase):
    def test_score_does_not_depend_on_padding(self):
        """Mesajın skoru, yanında kaç kelimelik mesajların işlendiğine göre değişmemeli."""
        torch.manual_seed(0)
        net, meta = SmishingNet().eval(), torch.zeros(1, len(META_FEATURES))
        vectors = torch.randn(1, 6, cfg.BERT_DIM)
        padded = torch.cat([vectors, torch.randn(1, 10, cfg.BERT_DIM)], dim=1)  # boş konumlarda anlamsız sayılar
        alone = net(vectors, torch.ones(1, 6, dtype=torch.bool), meta)
        in_batch = net(padded, torch.arange(16)[None] < 6, meta)
        self.assertAlmostEqual(alone.item(), in_batch.item(), places=5)


class ThresholdTest(unittest.TestCase):
    def setUp(self):
        """Yapay akış: normal ve tehdit skorları ayrı, ama saldırıya uğrayan tehditlerin skoru belirgin düşüyor."""
        rng = np.random.default_rng(0)
        self.labels = (rng.random(800) < 0.5).astype(int)
        logits = rng.normal(np.where(self.labels == 1, 3.0, -3.0), 1.0)
        self.clean = 1 / (1 + np.exp(-logits))
        self.attacked = 1 / (1 + np.exp(-(logits[:, None] - 4)))

    def stream(self, seed):
        return threshold.MessageStream(self.clean, self.attacked, self.labels, seed)

    def test_error_table_matches_direct_count(self):
        s = self.stream(1)
        flagged = s.scores[3] >= threshold.GRID[5]
        self.assertEqual(s.errors[3, 5, 0], np.sum(~flagged & (s.labels[3] == 1)))
        self.assertEqual(s.errors[3, 5, 1], np.sum(flagged & (s.labels[3] == 0)))

    def test_agent_beats_fixed_threshold_when_adapting_helps(self):
        """Dalgalar skorları belirgin düşürüyorsa ajan, en iyi sabit eşikten daha ucuza gelmeli."""
        fixed = threshold.best_fixed_threshold([self.stream(s) for s in range(100)])
        agent = threshold.DoubleQAgent().fit(self.stream, fixed, episodes=1000)
        streams = [self.stream(10_000 + s) for s in range(50)]

        def cost(thresholds):
            return np.mean([threshold.stream_metrics(s, x)["cost"] for s, x in zip(streams, thresholds)])

        adaptive, constant, best = cost([agent.run(s, fixed) for s in streams]), cost([fixed] * 50), cost(threshold.oracle_thresholds(streams))
        self.assertLess(best, adaptive)
        self.assertLess(adaptive, constant)

    def test_agent_does_not_see_the_future(self):
        """Bir pencerenin eşiği, o pencerenin içeriği değişse de aynı kalmalı."""
        agent = threshold.DoubleQAgent().fit(self.stream, 0.5, episodes=30)
        a = self.stream(5)
        before = agent.run(a, 0.5)
        a.errors[-1] = 99
        self.assertTrue(np.array_equal(before, agent.run(a, 0.5)))


if __name__ == "__main__":
    unittest.main()
