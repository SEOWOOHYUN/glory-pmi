"""NRMS baseline that runs on the GLORY data pipeline.

The loader still produces GLORY's subgraph batches so that NRMS sees exactly the
same training samples and the same validation impressions as GLORY. NRMS only
reads the clicked-news positions from those batches and ignores every graph
edge and entity input.

Structure (Wu et al., EMNLP 2019):
  news encoder : title words -> multi-head self-attention -> attention pooling
  user encoder : clicked news -> multi-head self-attention -> attention pooling
  click score  : dot product of candidate news and user vectors
The news and user encoders are the same classes GLORY uses, so the only
difference from GLORY is the missing global graph / entity parts.
"""
import torch.nn as nn

from models.component.nce_loss import NCELoss
from models.component.news_encoder import NewsEncoder
from models.component.user_encoder import UserEncoder
from models.base.layers import DotProduct


class NRMS(nn.Module):
    def __init__(self, cfg, glove_emb=None, entity_emb=None):
        super().__init__()
        self.cfg = cfg
        self.news_dim = cfg.model.head_num * cfg.model.head_dim

        # data_load.py calls model.module.local_news_encoder for validation,
        # so this attribute name has to stay the same as in GLORY.
        self.local_news_encoder = NewsEncoder(cfg, glove_emb)
        self.user_encoder = UserEncoder(cfg)
        self.click_predictor = DotProduct()
        self.loss_fn = NCELoss()

    def forward(self, subgraph, mapping_idx, candidate_news, candidate_entity, entity_mask, label=None):
        # mapping_idx: [batch, his_size], front-padded with -1
        mask = mapping_idx != -1
        mapping_idx = mapping_idx.masked_fill(~mask, 0)

        batch_size, num_clicked = mapping_idx.shape
        token_dim = candidate_news.shape[-1]

        # Encode every node of the batched subgraph once, then pick the clicked news.
        x_encoded = self.local_news_encoder(subgraph.x.view(1, -1, token_dim)).view(-1, self.news_dim)
        clicked_emb = x_encoded[mapping_idx].masked_fill(~mask.unsqueeze(-1), 0)
        clicked_emb = clicked_emb.view(batch_size, num_clicked, self.news_dim)

        user_emb = self.user_encoder(clicked_emb, mask)            # [batch, news_dim]
        cand_emb = self.local_news_encoder(candidate_news)         # [batch, npratio+1, news_dim]

        score = self.click_predictor(cand_emb, user_emb)            # [batch, npratio+1]
        loss = self.loss_fn(score, label)
        return loss, score

    def validation_process(self, subgraph, mappings, clicked_entity, candidate_emb, candidate_entity, entity_mask):
        # In validation, subgraph.x and candidate_emb are already news-encoder outputs.
        num_clicked = len(mappings)
        clicked_emb = subgraph.x[mappings, :].view(1, num_clicked, self.news_dim)

        user_emb = self.user_encoder(clicked_emb)                  # [1, news_dim]
        scores = self.click_predictor(candidate_emb.unsqueeze(0), user_emb)
        return scores.view(-1).cpu().tolist()
