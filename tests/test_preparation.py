import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('prepare_data', Path(__file__).resolve().parents[1] / 'scripts/prepare_data.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PreparationTests(unittest.TestCase):
    def test_adressa_temporal_candidates(self):
        # day 1 supplies histories and a negative pool; days 5/6/7 are targets.
        events = [('u', 'a', 1483228800), ('v', 'b', 1483228801),
                  ('w', 'c', 1483228802), ('u', 'd', 1483574400),
                  ('u', 'e', 1483660800), ('u', 'f', 1483747200)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'prepared'
            module.write_adressa(events, {n: n for n in 'abcdef'}, out, 3407, 1)
            train = (out / 'train/behaviors.tsv').read_text().strip().split('\t')
            val = (out / 'val/behaviors.tsv').read_text().strip().split('\t')
            test = (out / 'test/behaviors.tsv').read_text().strip().split('\t')
            self.assertEqual(train[3], 'N1')
            self.assertEqual(val[3], 'N1 N4')
            self.assertEqual(test[3], 'N1 N4 N5')
            self.assertNotIn('N5', train[4])
            self.assertNotIn('N6', val[4])
            self.assertEqual(len(val[4].split()), 2)
            self.assertEqual(len((out / 'train/news.tsv').read_text().splitlines()), 4)
            self.assertEqual(len((out / 'val/news.tsv').read_text().splitlines()), 5)
            with self.assertRaises(FileExistsError):
                module.write_adressa(events, {n: n for n in 'abcdef'}, out, 3407, 1)


DAY1 = 1483228800   # 2017-01-01 00:00 CET
DAY5 = 1483574400
DAY6 = 1483660800


def prepare(events, tmp, **kwargs):
    out = Path(tmp) / 'prepared'
    titles = {item for _, item, _ in events}
    info = module.write_adressa(events, {n: n for n in titles}, out, **kwargs)
    return out, info


def article_ids(events):
    """Mirror write_adressa: N1.. over articles sorted by name."""
    return {f'N{i + 1}': item
            for i, item in enumerate(sorted({item for _, item, _ in events}))}


def negatives_of(path, events):
    """Article names labelled 0, per row."""
    names = article_ids(events)
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split('\t')
        rows.append([names[t.rsplit('-', 1)[0]] for t in fields[4].split() if t.endswith('-0')])
    return rows


class PopularitySamplingTests(unittest.TestCase):
    def test_rejects_unknown_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                prepare([('u', 'a', DAY1)], tmp, negative_sampling='frequency')

    def test_records_mode_and_weight_in_metadata(self):
        events = [('z', 'x', DAY1), ('z', 'p', DAY5)]
        events += [(f'u{i}', 'h', DAY1) for i in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            _, info = prepare(events, tmp, negatives=1, negative_sampling='popularity')
            self.assertEqual(info['negative_sampling'], 'popularity')
            self.assertEqual(info['row_order'], 'global-time-order')
            self.assertIn('strictly before', info['negative_matching'])

    def test_no_future_article_becomes_a_negative(self):
        # 'f' first appears on day 6 and must never be a negative for the day-5 impression.
        events = [('z', 'x', DAY1), ('z', 'p', DAY5), ('z', 'f', DAY6)]
        events += [(f'u{i}', 'h', DAY1) for i in range(20)]
        with tempfile.TemporaryDirectory() as tmp:
            out, _ = prepare(events, tmp, negatives=5, negative_sampling='popularity')
            rows = negatives_of(out / 'train/behaviors.tsv', events)
            self.assertTrue(rows, 'expected a day-5 impression')
            for row in rows:
                self.assertNotIn('f', row)
                self.assertNotIn('p', row)        # the positive is never its own negative
                self.assertNotIn('x', row)        # nor is the user's history

    def test_negative_matches_an_unpopular_positive(self):
        """A positive seen for the first time now has no prior clicks, so pick a quiet article."""
        events = [('z', 'x', DAY1), ('c_reader', 'c', DAY1)]
        events += [(f'u{i}', 'h', DAY1) for i in range(20)]
        events += [('z', 'p', DAY5)]
        quiet = loud = 0
        for seed in range(20):
            with tempfile.TemporaryDirectory() as tmp:
                out, _ = prepare(events, tmp, seed=seed, negatives=1,
                                 negative_sampling='popularity')
                picked = negatives_of(out / 'train/behaviors.tsv', events)[0][0]
                quiet += picked == 'c'      # one earlier click, like the positive's zero
                loud += picked == 'h'       # twenty earlier clicks
        self.assertEqual(quiet, 20, f"matched to the wrong bucket: c={quiet} h={loud}")

    def test_negative_matches_a_popular_positive(self):
        """The same machinery must pick the busy article when the positive is busy."""
        events = [('z', 'x', DAY1), ('c_reader', 'c', DAY1)]
        events += [(f'u{i}', 'h', DAY1) for i in range(20)]
        events += [(f'v{i}', 'p', DAY1) for i in range(30)]   # the positive is already popular
        events += [('z', 'p', DAY5)]
        quiet = loud = 0
        for seed in range(20):
            with tempfile.TemporaryDirectory() as tmp:
                out, _ = prepare(events, tmp, seed=seed, negatives=1,
                                 negative_sampling='popularity')
                picked = negatives_of(out / 'train/behaviors.tsv', events)[-1][0]
                quiet += picked == 'c'
                loud += picked == 'h'
        self.assertEqual(loud, 20, f"matched to the wrong bucket: c={quiet} h={loud}")

    def test_simultaneous_clicks_do_not_inflate_each_others_popularity(self):
        """200 clicks on 'c' at the impression's own timestamp must not make 'c' popular yet."""
        events = [('z', 'x', DAY1), ('c_reader', 'c', DAY1)]
        events += [(f'u{i}', 'h', DAY1) for i in range(100)]
        events += [(f'sim{i}', 'c', DAY5) for i in range(200)]
        events += [('z', 'p', DAY5)]
        quiet = loud = 0
        for seed in range(20):
            with tempfile.TemporaryDirectory() as tmp:
                out, _ = prepare(events, tmp, seed=seed, negatives=1,
                                 negative_sampling='popularity')
                for row in negatives_of(out / 'train/behaviors.tsv', events):
                    if row and row[0] == 'c':
                        quiet += 1
                    elif row and row[0] == 'h':
                        loud += 1
        # Counting them would move 'c' to 201 clicks and out of the fresh positive's bucket.
        self.assertGreater(quiet, loud,
                           f"simultaneous clicks leaked into popularity: c={quiet} h={loud}")

    def test_matching_quality_is_reported(self):
        events = [('z', 'x', DAY1), ('c_reader', 'c', DAY1), ('z', 'p', DAY5)]
        events += [(f'u{i}', 'h', DAY1) for i in range(8)]
        with tempfile.TemporaryDirectory() as tmp:
            _, info = prepare(events, tmp, negatives=1, negative_sampling='popularity')
            quality = info['matching_quality']
            self.assertEqual(quality['negatives_drawn'], 1)
            self.assertIsNotNone(quality['mean_bucket_distance'])
            self.assertIn('impressions_with_fewer_negatives_than_requested', quality)


class SimultaneousTests(unittest.TestCase):
    def test_simultaneous_clicks_are_not_each_others_history(self):
        events = [('u', 'a', 1483228800), ('v', 'b', 1483228801),
                  ('u', 'c', 1483574400), ('u', 'd', 1483574400)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'prepared'
            module.write_adressa(events, {n: n for n in 'abcd'}, out, negatives=1)
            rows = [row.split('\t') for row in (out / 'train/behaviors.tsv').read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual([row[3] for row in rows], ['N1', 'N1'])


if __name__ == '__main__':
    unittest.main()
