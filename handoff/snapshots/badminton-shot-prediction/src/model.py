"""Causal transformer for shot type, annotated landing zone, and rally end."""
from __future__ import annotations

import torch
from torch import nn


class ShotTransformer(nn.Module):
    def __init__(self, num_players, d_model=128, player_dim=32, layers=4, heads=4, dropout=0.1, use_player=True, max_context=40):
        super().__init__()
        self.config = dict(num_players=num_players, d_model=d_model, player_dim=player_dim, layers=layers, heads=heads, dropout=dropout, use_player=use_player, max_context=max_context)
        self.use_player = use_player
        self.shot = nn.Embedding(10, d_model, padding_idx=0)
        self.landing = nn.Embedding(17, d_model, padding_idx=0)
        self.position = nn.Embedding(17, d_model, padding_idx=0)
        self.opponent = nn.Embedding(17, d_model, padding_idx=0)
        self.player = nn.Embedding(num_players, player_dim)
        self.player_proj = nn.Linear(player_dim, d_model, bias=False)
        self.stroke_index = nn.Embedding(128, d_model)
        self.score = nn.Sequential(nn.Linear(4, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.query = nn.Parameter(torch.zeros(d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, d_model * 4, dropout, batch_first=True, norm_first=True, activation='gelu')
        self.trunk = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.shot_head = nn.Linear(d_model, 9)
        self.zone_head = nn.Linear(d_model, 16)
        self.end_head = nn.Linear(d_model, 1)

    def forward(self, tokens, lengths, next_player):
        b, n, _ = tokens.shape
        ids = tokens.long()
        scores = tokens[:, :, 6:8] / 30.0
        lead = (scores[:, :, :1] - scores[:, :, 1:2]).abs()
        high = scores.max(-1, keepdim=True).values
        game_point = ((high >= 20/30) & (lead >= 0.999/30)) | (high >= 29/30)
        score_inputs = torch.cat([scores, scores[:, :, :1] - scores[:, :, 1:2], game_point.float()], dim=-1)
        embedded = self.shot(ids[:,:,0]) + self.landing(ids[:,:,1]) + self.position(ids[:,:,2]) + self.opponent(ids[:,:,3])
        embedded = embedded + self.stroke_index(ids[:,:,5].clamp(0,127)) + self.score(score_inputs)
        if self.use_player:
            embedded = embedded + self.player_proj(self.player(ids[:,:,4]))
        query = self.query.expand(b, 1, -1)
        if self.use_player:
            query = query + self.player_proj(self.player(next_player)).unsqueeze(1)
        positions = torch.arange(n+1, device=tokens.device).unsqueeze(0)
        padded = torch.zeros(b, n+1, embedded.shape[-1], device=tokens.device, dtype=embedded.dtype)
        padded[:, :n] = embedded
        padded[torch.arange(b, device=tokens.device), lengths] = query.squeeze(1)
        key_padding = positions > lengths.unsqueeze(1)
        causal = torch.triu(torch.ones(n+1, n+1, device=tokens.device, dtype=torch.bool), diagonal=1)
        hidden = self.trunk(padded, mask=causal, src_key_padding_mask=key_padding)
        final = self.norm(hidden[torch.arange(b, device=tokens.device), lengths])
        return self.shot_head(final), self.zone_head(final), self.end_head(final).squeeze(-1)


def loss_terms(outputs, shot, zone, end, zone_weight=1.0, end_weight=0.3):
    shot_loss = nn.functional.cross_entropy(outputs[0], shot)
    valid_zone = zone >= 0
    zone_loss = nn.functional.cross_entropy(outputs[1][valid_zone], zone[valid_zone]) if valid_zone.any() else shot_loss.new_zeros(())
    valid_end = end >= 0
    end_loss = nn.functional.binary_cross_entropy_with_logits(outputs[2][valid_end], end[valid_end]) if valid_end.any() else shot_loss.new_zeros(())
    return shot_loss + zone_weight * zone_loss + end_weight * end_loss, (shot_loss, zone_loss, end_loss)
