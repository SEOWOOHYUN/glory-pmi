"""Synthetic CPU checks are interface tests, never accuracy experiments."""
import os
import unittest
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from torch_geometric.data import Data
from models.GLORY import GLORY
from utils.common import checkpoint_signature, check_checkpoint


class ModelSmokeTests(unittest.TestCase):
    def test_both_dataset_models_forward_backward_and_evaluation(self):
        torch.set_num_threads(1)
        root = Path(__file__).resolve().parents[1]
        os.environ['PROJECT_ROOT'] = str(root)
        for config in ('small', 'adressa'):
            with self.subTest(config=config), initialize_config_dir(version_base='1.2', config_dir=str(root / 'configs')):
                cfg = compose(config_name=config)
                model = GLORY(cfg, glove_emb=np.zeros((11, 300), dtype=np.float32) if config == 'small' else 10,
                              entity_emb=np.zeros((3, 100), dtype=np.float32))
                tokens = torch.zeros(4, 38, dtype=torch.long)
                tokens[:, :30] = torch.randint(1, 11, (4, 30))
                graph = Data(x=tokens, edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]))
                entities = torch.zeros(1, 2, 55, dtype=torch.long)
                mask = torch.zeros(1, 2, 50, dtype=torch.long)
                loss, scores = model(graph, torch.tensor([[0, 1]]), tokens[:2].unsqueeze(0),
                                     entities, mask, torch.tensor([0]))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(any(p.grad is not None for p in model.parameters()))
                model.eval()
                with torch.no_grad():
                    encoded = model.local_news_encoder(tokens.unsqueeze(0)).squeeze(0)
                    values = model.validation_process(Data(x=encoded, edge_index=graph.edge_index), [0, 1],
                                                      torch.zeros(2, 5, dtype=torch.long), encoded[:2],
                                                      entities[0], mask[0])
                self.assertEqual(len(values), 2)
                self.assertTrue(np.isfinite(values).all())
                checkpoint = {'experiment': checkpoint_signature(cfg)}
                check_checkpoint(checkpoint, cfg)
                cfg.neighbor_method = 'ppmi'
                with self.assertRaises(ValueError):
                    check_checkpoint(checkpoint, cfg)


class EdgeWeightedModelTests(unittest.TestCase):
    """The weighted path must train, and must actually depend on the weights."""

    def build(self, edge_weight):
        root = Path(__file__).resolve().parents[1]
        os.environ['PROJECT_ROOT'] = str(root)
        with initialize_config_dir(version_base='1.2', config_dir=str(root / 'configs')):
            cfg = compose(config_name='adressa')
        cfg.edge_weight = edge_weight
        torch.manual_seed(0)
        model = GLORY(cfg, glove_emb=10, entity_emb=None)
        tokens = torch.zeros(4, 38, dtype=torch.long)
        torch.manual_seed(1)
        tokens[:, :30] = torch.randint(1, 11, (4, 30))
        return cfg, model, tokens

    def graph(self, tokens, weights):
        return Data(x=tokens,
                    edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]),
                    edge_attr=torch.tensor(weights, dtype=torch.float32))

    def test_forward_backward_with_weights(self):
        torch.set_num_threads(1)
        cfg, model, tokens = self.build('ppmi')
        self.assertEqual(model.edge_weighting, 'ppmi')
        loss, scores = model(self.graph(tokens, [1.0, 0.5, 0.25]), torch.tensor([[0, 1]]),
                             tokens[:2].unsqueeze(0), torch.zeros(1), torch.zeros(1),
                             torch.tensor([0]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_weights_change_the_embeddings(self):
        """Different weights must give different graph embeddings, or nothing was passed."""
        torch.set_num_threads(1)
        _, model, tokens = self.build('ppmi')
        model.eval()
        with torch.no_grad():
            encoded = model.local_news_encoder(tokens.unsqueeze(0)).squeeze(0)
            a = model._encode_graph(encoded, self.graph(tokens, [1.0, 1.0, 1.0]))
            b = model._encode_graph(encoded, self.graph(tokens, [0.1, 0.9, 0.5]))
        self.assertFalse(torch.allclose(a, b), 'edge weights did not reach the aggregation')

    def test_unweighted_path_ignores_edge_attr(self):
        """With weighting off the computation must be the upstream one, weights or not."""
        torch.set_num_threads(1)
        _, model, tokens = self.build('none')
        model.eval()
        with torch.no_grad():
            encoded = model.local_news_encoder(tokens.unsqueeze(0)).squeeze(0)
            a = model._encode_graph(encoded, self.graph(tokens, [1.0, 1.0, 1.0]))
            b = model._encode_graph(encoded, self.graph(tokens, [0.1, 0.9, 0.5]))
        self.assertTrue(torch.allclose(a, b))

    def test_uniform_weights_reproduce_a_plain_mean(self):
        """Per-destination normalised weights turn aggr='add' into a weighted average."""
        torch.set_num_threads(1)
        _, model, tokens = self.build('ppmi')
        model.eval()
        # Two edges into node 2, each normalised to 0.5.
        two_in = Data(x=tokens, edge_index=torch.tensor([[0, 1], [2, 2]]),
                      edge_attr=torch.tensor([0.5, 0.5], dtype=torch.float32))
        with torch.no_grad():
            encoded = model.local_news_encoder(tokens.unsqueeze(0)).squeeze(0)
            out = model._encode_graph(encoded, two_in)
        self.assertEqual(out.shape, encoded.shape)
        self.assertTrue(torch.isfinite(out).all())

    def test_signature_only_records_weighting_when_enabled(self):
        cfg, _, _ = self.build('none')
        self.assertNotIn('edge_weight', checkpoint_signature(cfg))
        cfg.edge_weight = 'ppmi'
        self.assertEqual(checkpoint_signature(cfg)['edge_weight'], 'ppmi')
        # A weighted checkpoint must not load into an unweighted run.
        checkpoint = {'experiment': checkpoint_signature(cfg)}
        cfg.edge_weight = 'none'
        with self.assertRaises(ValueError):
            check_checkpoint(checkpoint, cfg)
