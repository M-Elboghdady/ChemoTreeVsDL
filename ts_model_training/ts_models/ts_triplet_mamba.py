import math
import torch
import torch.nn as nn
from mamba_ssm import Mamba
from .ts_model import TimeSeriesModel


class ContinuousEmbedding(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        d = max(1, int(math.sqrt(hid_dim)))
        self.W1 = nn.Parameter(torch.empty(1, d))
        self.b1 = nn.Parameter(torch.zeros(d))
        self.W2 = nn.Parameter(torch.empty(d, hid_dim))
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)

    def forward(self, x):
        x = x.unsqueeze(-1)
        x = torch.tanh(x @ self.W1 + self.b1)
        return x @ self.W2


class FusionAttention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.W = nn.Parameter(torch.empty(hid_dim, hid_dim))
        self.b = nn.Parameter(torch.zeros(hid_dim))
        self.u = nn.Parameter(torch.empty(hid_dim, 1))
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.u)

    def forward(self, x, mask):
        a = torch.tanh(x @ self.W + self.b) @ self.u
        a = a.squeeze(-1)
        a = a.masked_fill(~mask.bool(), torch.finfo(a.dtype).min)
        return torch.softmax(a, dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MambaLayer(nn.Module):
    def __init__(self, hid_dim, d_state, d_conv, expand, dropout):
        super().__init__()
        self.norm = RMSNorm(hid_dim)
        self.mamba = Mamba(
            d_model=hid_dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(self.mamba(self.norm(x)))


class MambaBlock(nn.Module):
    def __init__(self, hid_dim, num_layers, d_state, d_conv, expand, dropout):
        super().__init__()
        self.layers = nn.ModuleList([
            MambaLayer(hid_dim, d_state, d_conv, expand, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TRIPLET_MAMBA_TS(TimeSeriesModel):
    def __init__(self, args):
        super().__init__(args)

        H = int(args.hid_dim)
        self.V = int(args.V)
        self.dropout_prob = float(args.dropout)
        self.pretrain = args.train_mode == "pretrain"

        self.time_emb = ContinuousEmbedding(H)
        self.value_emb = ContinuousEmbedding(H)
        self.variable_emb = nn.Embedding(self.V, H)
        self.dropout = nn.Dropout(self.dropout_prob)

        self.blocks = nn.ModuleList([
            MambaBlock(
                H,
                int(getattr(args, "num_layers", 2)),
                int(getattr(args, "d_state", 64)),
                int(getattr(args, "d_conv", 4)),
                int(getattr(args, "expand", 2)),
                self.dropout_prob,
            )
            for _ in range(int(getattr(args, "num_blocks", 2)))
        ])

        self.final_norm = RMSNorm(H)
        self.fusion_att = FusionAttention(H)

        if self.pretrain:
            self.forecast_head = nn.Linear(self.ts_demo_emb_size, self.V)

    def apply_variable_mask(self, varis, obs_mask):
        B = varis.size(0)
        var_mask = torch.rand(B, self.V, device=varis.device) <= self.dropout_prob
        mask = obs_mask.clone()

        for v in range(self.V):
            pos = (varis == v) & var_mask[:, v:v + 1]
            mask = mask.masked_fill(pos, 0)

        return mask

    def forecast_loss(self, emb, values, mask):
        pred = self.forecast_head(emb)
        mask = mask.float()
        denom = mask.sum()

        if denom.item() == 0:
            raise RuntimeError("Triplet-Mamba pretrain batch has no forecast targets")

        return (mask * (pred - values).pow(2)).sum() / denom

    def forward(
        self,
        values,
        times,
        varis,
        obs_mask,
        demo,
        labels=None,
        forecast_values=None,
        forecast_mask=None,
    ):
        if self.training:
            obs_mask = self.apply_variable_mask(varis, obs_mask)

        x = (
            self.time_emb(times.float())
            + self.value_emb(values.float())
            + self.variable_emb(varis.long())
        )
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        att = self.fusion_att(x, obs_mask).unsqueeze(-1)
        ts_emb = (x * att).sum(dim=1)
        demo_emb = self.demo_emb(demo)
        emb = torch.cat((ts_emb, demo_emb), dim=-1)

        if self.pretrain:
            return self.forecast_loss(
                emb,
                forecast_values,
                forecast_mask,
            ), emb

        return self.binary_head(emb)[:, 0], emb
