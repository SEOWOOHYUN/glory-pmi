"""Per-destination edge weights, so PMI reaches the aggregation and not only the ranking.

Upstream GLORY selects the top-k incoming neighbours by count and then treats every
selected edge identically: `GatedGraphConv(aggr='add')` is called without `edge_weight`,
so a transition observed once and one observed five hundred times contribute the same
message. Measured on MIND-small, that is why changing the ranking does not change the
predictions -- PPMI replaces 42.49% of the selected slots and 88% of the nodes in the
2-hop subgraph the model actually sees, yet validation AUC moves -0.000601 with a 95%
interval of [-0.001528, +0.000325].

The scores here are the same quantities `neighbor_scoring.score_edges` computes, kept in
one place so the ranking and the weighting can never drift apart:

    count       = c_ij
    ppmi        = max(0, log(c_ij * N / (o_i * d_j)))
    shrunk_ppmi = c_ij / (c_ij + lambda) * ppmi

Each score is then divided by the total score arriving at its destination, which turns
`aggr='add'` into a weighted average and keeps activations on the same scale as the
unweighted path. Normalisation uses the whole graph, not the induced subgraph, so an
edge's influence is a property of the global graph rather than of whichever user pulled
it in; weights inside one subgraph therefore need not sum to one. A destination whose
incoming scores are all zero falls back to uniform 1/in-degree, which reproduces the
unweighted behaviour exactly for that node instead of silently dropping it.

The integer counts on disk are never modified.
"""
import torch

METHODS = ('none', 'count', 'ppmi', 'shrunk_ppmi')


def edge_weights(edge_index, counts, method, shrinkage, num_nodes):
    """Weights aligned with `edge_index` columns, or None to keep the unweighted path.

    Args:
        edge_index: [2, E] long tensor, row 0 sources and row 1 destinations.
        counts: [E] integer co-click counts, as stored in the graph's `edge_attr`.
        method: one of METHODS.
        shrinkage: lambda for 'shrunk_ppmi'; ignored otherwise.
        num_nodes: node count of the graph the edges index into.
    """
    if method not in METHODS:
        raise ValueError(f'unknown edge weighting {method!r}; expected one of {METHODS}')
    if method == 'none':
        return None
    if shrinkage < 0 or not torch.isfinite(torch.tensor(float(shrinkage))):
        raise ValueError('shrinkage must be finite and non-negative')
    if edge_index.numel() == 0:
        return torch.zeros(0, dtype=torch.float32)

    counts = counts.reshape(-1).to(torch.float64)
    if counts.numel() != edge_index.size(1):
        raise ValueError('counts must have one entry per edge')
    if torch.any(counts <= 0) or torch.any(counts != counts.round()):
        raise ValueError('edge counts must be positive integers')

    source, destination = edge_index[0], edge_index[1]

    def totals(index):
        return torch.zeros(num_nodes, dtype=torch.float64).scatter_add_(0, index, counts)

    if method == 'count':
        score = counts.clone()
    else:
        outgoing, incoming = totals(source), totals(destination)
        lift = counts * counts.sum() / (outgoing[source] * incoming[destination])
        score = torch.clamp(torch.log(lift), min=0.0)
        if method == 'shrunk_ppmi':
            score = score * counts / (counts + shrinkage)

    arriving = torch.zeros(num_nodes, dtype=torch.float64).scatter_add_(0, destination, score)
    in_degree = torch.zeros(num_nodes, dtype=torch.float64).scatter_add_(
        0, destination, torch.ones_like(score))
    denominator = arriving[destination]
    weight = torch.where(denominator > 0,
                         score / denominator,
                         1.0 / in_degree[destination])
    return weight.to(torch.float32)


def describe(method, shrinkage):
    """Short label for run names and manifests."""
    if method == 'shrunk_ppmi':
        return f'{method}{float(shrinkage):g}'
    return method
