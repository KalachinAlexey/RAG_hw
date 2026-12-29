import json
import unittest
from types import SimpleNamespace

from src.corpus import ROOT, parse_book, read_questions
from src.evaluate import metrics, summarize
from src.search import BaselineIndex, Chunk, Index, StructureAwareIndex


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sections = parse_book()

    def test_book(self):
        sections = self.sections
        self.assertEqual(len(sections), 67)
        self.assertEqual(len(sections["2"].children), 8)
        self.assertEqual(len(sections["3"].children), 7)
        self.assertEqual(sections["2.4.3.2"].parent_id, "2.4.3")
        self.assertIn("git status -s", sections["2.2.4"].text)
        self.assertNotIn("git status -s", sections["2.2"].text)
        for sid, section in sections.items():
            self.assertTrue(section.text)
            self.assertNotIn("prev | next", section.text)
            if section.parent_id:
                self.assertIn(sid, sections[section.parent_id].children)

    def test_cross_references(self):
        self.assertEqual(sum(len(s.references) for s in self.sections.values()), 10)
        self.assertEqual(self.sections["3.6.1"].references["/book/ru/v2/ch00/r_basic_merging"], "3.2.2")
        self.assertEqual(self.sections["3.6.4"].references["/book/ru/v2/ch00/r_merge_rebase_work"], "3.6.3")

    def test_questions(self):
        groups = json.loads((ROOT / "data/questions.json").read_text(encoding="utf-8"))
        self.assertEqual(len(read_questions(groups, self.sections)), 30)
        groups["cross-reference"][0]["gold_section_ids"] = ["2.1"]
        with self.assertRaises(ValueError):
            read_questions(groups, self.sections)


class SearchTests(unittest.TestCase):
    def setUp(self):
        # Для проверки алгоритмов не запускаем загрузку модели и кэша из __init__.
        self.baseline = BaselineIndex.__new__(BaselineIndex)
        self.structured = StructureAwareIndex.__new__(StructureAwareIndex)

    def test_overlap_and_boundaries(self):
        chunks = Index.windows(list(range(7)), list("aabbbbb"), 4, 1)
        self.assertEqual([x.token_ids for x in chunks], [[0, 1, 2, 3], [3, 4, 5, 6]])
        self.assertEqual(chunks[0].counts, {"a": 2, "b": 2})
        self.assertEqual(chunks[1].counts, {"b": 4})

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            Index.windows([1], ["a"], 1, 1)

    def test_baseline_deduplication(self):
        chunks = [Chunk([1, 2, 3], {"a": 1, "b": 2}), Chunk([4], {"a": 1})]
        self.baseline.chunks = chunks
        self.assertEqual(list(self.baseline.section_scores([0.8, 0.7])), ["b", "a"])
        self.assertEqual(list(self.baseline.section_scores([0.8, 0.9])), ["a", "b"])

    def test_section_scoring(self):
        self.assertAlmostEqual(StructureAwareIndex.aggregate([0.6, 0.7, 0.9, 0.8, 0.1]), 1.55 / 1.875)
        chunks = [Chunk([1], {"a": 1}), Chunk([2], {"a": 1}), Chunk([3], {"b": 1})]
        self.structured.chunks = chunks
        scores = self.structured.section_scores([0.8, 0.9, 0.75])
        self.assertAlmostEqual(scores["a"], 1.3 / 1.5)
        self.assertEqual(scores["b"], 0.75)

    def test_normalization_uses_only_present_weights(self):
        self.assertEqual(StructureAwareIndex.aggregate([]), 0.0)
        for count in range(1, 6):
            self.assertAlmostEqual(StructureAwareIndex.aggregate([0.8] * count), 0.8)
        self.assertAlmostEqual(StructureAwareIndex.aggregate([0.5, 0.9, 0.7]), (0.9 + 0.35 + 0.125) / 1.75)

    def test_repeated_weak_matches_do_not_beat_a_stronger_one(self):
        self.assertGreater(StructureAwareIndex.aggregate([0.92]), StructureAwareIndex.aggregate([0.81, 0.80, 0.79, 0.78]))

    def test_lift(self):
        sections = {
            "2": SimpleNamespace(parent_id=None, children=["2.1", "2.2"]),
            "2.1": SimpleNamespace(parent_id="2", children=["2.1.1", "2.1.2", "2.1.3", "2.1.4"]),
            "2.2": SimpleNamespace(parent_id="2", children=[]),
            "2.1.1": SimpleNamespace(parent_id="2.1", children=[]),
            "2.1.2": SimpleNamespace(parent_id="2.1", children=[]),
        }
        scores = {"2": 0.1, "2.1": 0.4, "2.2": 0.5, "2.1.1": 0.8, "2.1.2": 0.9}
        self.structured.sections = sections
        result = self.structured.lift(scores)
        self.assertAlmostEqual(result["2.1"], 0.9 + 0.3 * 0.8)
        self.assertEqual(result["2.1.2"], 0.9)
        self.assertEqual(result["2"], 0.1)
        sections["2.1"].children.append("2.1.5")
        self.assertEqual(self.structured.lift(scores), scores)

    def test_lift_uses_only_top_15(self):
        book = parse_book()
        scores = {sid: 0.0 for sid in book}
        for sid in list(book)[:14]:
            scores[sid] = 1.0
        scores.update({"3.4.1": 0.9, "3.4.2": 0.8})
        self.structured.sections = book
        self.assertEqual(self.structured.lift(scores)["3.4"], 0.0)


class MetricTests(unittest.TestCase):
    def test_cutoffs_and_first_relevant(self):
        ids = [str(n) for n in range(1, 12)]
        for gold, hit, rr in [(["5", "1"], 1, 1), (["5"], 1, 0.2), (["6"], 0, 1/6),
                              (["10"], 0, 0.1), (["11"], 0, 0), (["3.1"], 0, 0)]:
            self.assertEqual(metrics(ids, gold), {"hit@5": hit, "rr@10": rr})

    def test_mrr_includes_misses(self):
        rows = []
        for category in ("local", "hierarchical", "cross-reference"):
            for top in (["x", "y"], []):
                values = metrics(top, ["y"])
                rows.append(dict(type=category, baseline=values, structure_aware=values))
        for row in summarize(rows):
            self.assertEqual((row["hit@5"], row["mrr@10"]), (0.5, 0.25))


if __name__ == "__main__":
    unittest.main()
