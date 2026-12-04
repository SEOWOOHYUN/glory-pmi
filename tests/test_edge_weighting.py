import math
import unittest

import torch

from dataload.edge_weighting import METHODS, describe, edge_weights
from dataload.neighbor_scoring import score_edges


def as_tensors(counts):
    edges = sorted(counts)
    index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t().contiguous()
    attr = torch.tensor([counts[e] for e in edges], dtype=torch.long)
    return edges, index, attr


class EdgeWeightingTests(unittest.TestCase):
    def test_none_keeps_the_unweighted_path(self):
        _, index, attr = as_tensors({(1, 2): 3})
        self.assertIsNone(edge_weights(index, attr, 'none', 5, 4))

    def test_rejects_unknown_method_and_bad_counts(self):
        _, index, attr = as_tensors({(1, 2): 3})
        with self.assertRaises(ValueError):
            edge_weights(index, attr, 'tfidf', 5, 4)
        with self.assertRaises(ValueError):
            edge_weights(index, torch.tensor([0]), 'count', 5, 4)
        with self.assertRaises(ValueError):
            edge_weights(index, attr, 'shrunk_ppmi', -1, 4)

    def test_weights_sum_to_one_per_destination(self):
        counts = {(1, 3): 4, (2, 3): 1, (1, 4): 2, (2, 4): 6, (3, 4): 2}
        edges, index, attr = as_tensors(counts)
        for method in ('count', 'ppmi', 'shrunk_ppmi'):
            weight = edge_weights(index, attr, method, 5, 5)
            arriving = {}
            for (_, dst), w in zip(edges, weight.tolist()):
                arriving[dst] = arriving.get(dst, 0.0) + w
            for dst, total in arriving.items():
                self.assertAlmostEqual(total, 1.0, places=5,
                                       msg=f'{method}: destination {dst} sums to {total}')

    def test_matches_the_ranking_scores_it_normalises(self):
        """A weight must be its score's share of the destination, using score_edges itself."""
        counts = {(1, 3): 4, (2, 3): 1, (1, 4): 2, (2, 4): 6, (3, 4): 2}
        edges, index, attr = as_tensors(counts)
        for method, shrinkage in (('count', 0), ('ppmi', 0), ('shrunk_ppmi', 5)):
            scores = score_edges(counts, method, shrinkage)
            arriving = {}
            for src, dst in edges:
                arriving[dst] = arriving.get(dst, 0.0) + scores[src, dst]
            weight = edge_weights(index, attr, method, shrinkage, 5).tolist()
            for (src, dst), got in zip(edges, weight):
                total = arriving[dst]
                expected = scores[src, dst] / total if total > 0 else None
                if expected is not None:
                    self.assertAlmostEqual(got, expected, places=5, msg=f'{method} {src}->{dst}')

    def test_ordering_follows_the_score_not_the_count(self):
        """PPMI must be able to outweigh a larger raw count, or weighting adds nothing."""
        # 1 is a hub (large out-degree), 2 is rare, both point at 4.
        counts = {(1, 4): 6, (2, 4): 2, (1, 5): 50, (1, 6): 50}
        edges, index, attr = as_tensors(counts)
        by_count = dict(zip(edges, edge_weights(index, attr, 'count', 0, 7).tolist()))
        by_ppmi = dict(zip(edges, edge_weights(index, attr, 'ppmi', 0, 7).tolist()))
        self.assertGreater(by_count[(1, 4)], by_count[(2, 4)])
        self.assertGreater(by_ppmi[(2, 4)], by_ppmi[(1, 4)])

    def test_all_zero_scores_fall_back_to_uniform(self):
        """A single edge has zero PPMI; the node must behave as in the unweighted path."""
        counts = {(1, 2): 3}
        _, index, attr = as_tensors(counts)
        self.assertEqual(score_edges(counts, 'ppmi', 0)[1, 2], 0.0)
        self.assertAlmostEqual(edge_weights(index, attr, 'ppmi', 0, 3).item(), 1.0, places=6)

        two = {(1, 3): 2, (2, 3): 2, (1, 4): 2, (2, 4): 2}
        edges, index, attr = as_tensors(two)
        weight = edge_weights(index, attr, 'ppmi', 0, 5).tolist()
        self.assertTrue(all(math.isclose(w, 0.5, abs_tol=1e-6) for w in weight), weight)

    def test_large_shrinkage_approaches_the_count_weighted_ppmi_limit(self):
        """As lambda grows, c/(c+lambda) -> c/lambda and the lambda cancels in the
        normalisation, so weights converge to normalised c*ppmi -- not to plain ppmi."""
        # Each source points only at node 4, so both in-edges keep a positive PPMI and
        # the limit is reachable; node 3 supplies the rest of the transition mass.
        counts = {(1, 4): 10, (2, 4): 2, (3, 5): 50}
        edges, index, attr = as_tensors(counts)
        scores = score_edges(counts, 'ppmi', 0)
        self.assertGreater(scores[1, 4], 0)
        self.assertGreater(scores[2, 4], 0)

        limit_total = sum(counts[e] * scores[e] for e in ((1, 4), (2, 4)))
        limit = {e: counts[e] * scores[e] / limit_total for e in ((1, 4), (2, 4))}

        gaps = []
        for shrinkage in (1, 100):
            got = dict(zip(edges, edge_weights(index, attr, 'shrunk_ppmi', shrinkage, 6).tolist()))
            gaps.append(abs(got[(1, 4)] - limit[(1, 4)]))
        self.assertLess(gaps[1], gaps[0], f'shrinkage did not approach the limit: {gaps}')
        self.assertLess(gaps[1], 0.02, f'lambda=100 should be close to the limit: {gaps[1]}')

    def test_empty_graph(self):
        index = torch.zeros((2, 0), dtype=torch.long)
        self.assertEqual(edge_weights(index, torch.zeros(0), 'ppmi', 0, 1).numel(), 0)

    def test_describe_labels_lambda_only_for_shrinkage(self):
        self.assertEqual(describe('ppmi', 5), 'ppmi')
        self.assertEqual(describe('shrunk_ppmi', 5), 'shrunk_ppmi5')
        self.assertIn('none', METHODS)


if __name__ == '__main__':
    unittest.main()
