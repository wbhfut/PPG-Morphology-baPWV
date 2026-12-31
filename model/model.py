"""Morphology-guided PPG model with a CNN-TCN encoder and cross-attention."""
import math
import torch
from torch import nn
from torch.nn import functional as F

GROUPS = [[0, 7, 8], [1], [3, 2, 4], [5, 6], [9]]

class MultiScaleStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.paths = nn.ModuleList([nn.Conv1d(1, 8, k, padding=k // 2) for k in (3, 7, 15)])
        self.norm = nn.GroupNorm(6, 24)

    def forward(self, x):
        return F.gelu(self.norm(torch.cat([path(x) for path in self.paths], 1)))

class TCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.dw1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, groups=channels)
        self.pw1 = nn.Conv1d(channels, channels, 1)
        self.n1 = nn.GroupNorm(8, channels)
        self.dw2 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, groups=channels)
        self.pw2 = nn.Conv1d(channels, channels, 1)
        self.n2 = nn.GroupNorm(8, channels)
        self.dropout = nn.Dropout(0.10)

    def forward(self, x):
        residual = x
        x = self.dropout(F.gelu(self.n1(self.pw1(self.dw1(x)))))
        x = self.dropout(self.n2(self.pw2(self.dw2(x))))
        return F.gelu(residual + x)

class LocalAttention(nn.Module):
    def __init__(self, fixed_query=False, no_local=False):
        super().__init__()
        self.fixed_query, self.no_local = fixed_query, no_local
        if fixed_query:
            self.query = nn.Parameter(torch.empty(5, 16))
            nn.init.normal_(self.query, std=.02)
        else:
            self.family = nn.ModuleList([nn.Linear(len(g), 16) for g in GROUPS])
        self.local = nn.Linear(32, 16)
        self.q, self.k, self.v, self.out = [nn.Linear(16, 16) for _ in range(4)]
        self.dropout = nn.Dropout(.1)
        self.gamma, self.beta = nn.Linear(16, 8), nn.Linear(16, 8)
        self.head = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 1))
        phase = torch.arange(8, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, 16, 2) * (-math.log(10000.) / 16))
        pe = torch.zeros(8, 16)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(phase * div), torch.cos(phase * div)
        self.register_buffer("position", pe)

    def forward(self, effects, local, w, return_attention=False):
        if self.fixed_query:
            ht = self.query[None].expand(len(w), -1, -1)
        else:
            ht = torch.stack([torch.tanh(layer(effects[:, g]))
                              for layer, g in zip(self.family, GROUPS)], 1)
        if self.no_local:
            local = local.mean(1, keepdim=True).expand(-1, 8, -1)
        wt = torch.tanh(self.local(local)) + self.position[None]
        q = self.q(ht).reshape(-1, 5, 2, 8).transpose(1, 2)
        k = self.k(wt).reshape(-1, 8, 2, 8).transpose(1, 2)
        v = self.v(wt).reshape(-1, 8, 2, 8).transpose(1, 2)
        attn = (q @ k.transpose(-1, -2) / math.sqrt(8)).softmax(-1)
        attended = (self.dropout(attn) @ v).transpose(1, 2).reshape(-1, 5, 16)
        z = self.out(attended).mean(1)
        transformed = (1 + torch.tanh(self.gamma(z))) * w + self.beta(z)
        y = self.head(transformed).squeeze(1)
        return (y, attn) if return_attention else y

class Wave(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = MultiScaleStem()
        self.in_proj = nn.Conv1d(24, 32, 1)
        self.blocks = nn.ModuleList([TCNBlock(32, d) for d in (1, 2, 4, 8)])
        self.beat_proj = nn.Linear(64, 64)
        self.subject_proj = nn.Sequential(nn.Linear(145, 64), nn.GELU())

    def forward(self, wave, duration, mask, beat_quality):
        b, n, length = wave.shape
        x = self.in_proj(self.stem(wave.reshape(b * n, 1, length)))
        for block in self.blocks:
            x = block(x)
        beat = F.gelu(self.beat_proj(torch.cat([x.mean(-1), x.amax(-1)], 1))).reshape(b, n, 64)
        weight = mask.to(beat.dtype) * beat_quality.clamp_min(0)
        weight3 = weight.unsqueeze(-1)
        denom = weight3.sum(1).clamp_min(1e-6)
        mean = (beat * weight3).sum(1) / denom
        std = torch.sqrt((((beat - mean[:, None]) ** 2) * weight3).sum(1) / denom + 1e-8)
        md = (duration * weight).sum(1, keepdim=True) / weight.sum(1, keepdim=True).clamp_min(1e-6)
        phase = wave.reshape(b, n, 16, 16).mean(-1)
        summary = (phase * weight3).sum(1) / denom
        z = self.subject_proj(torch.cat([mean, md, std, summary], 1))
        local = x.reshape(b, n, 32, 8, length // 8).mean(-1)
        local = (local * weight[:, :, None, None]).sum(1) / denom[:, :, None]
        out = dict(z=z, local=local.transpose(1, 2))
        if hasattr(self, "prediction_head"):
            out["prediction"] = self.prediction_head(z).squeeze(1)
        return out


class GAM(nn.Module):
    def __init__(self, knots):
        super().__init__()
        if knots.shape != (10, 6) or not torch.isfinite(knots).all():
            raise ValueError("knots must be finite [10,6]")
        if not (knots[:, 1:] > knots[:, :-1]).all():
            raise ValueError("knots must be strictly increasing")
        self.register_buffer("knots", knots.detach().clone().float())
        self.values = nn.Parameter(torch.zeros_like(self.knots))

    def forward(self, h):
        effects = []
        for j in range(10):
            k = self.knots[j].contiguous()
            ix = torch.bucketize(h[:, j].contiguous(), k).sub(1).clamp(0, 4)
            t = ((h[:, j] - k[ix]) / (k[ix+1] - k[ix]).clamp_min(1e-5)).clamp(0, 1)
            effects.append(self.values[j, ix] * (1-t) + self.values[j, ix+1] * t)
        return torch.stack(effects, 1)

    def smoothness(self):
        v = self.values
        return (v[:, 2:] - 2*v[:, 1:-1] + v[:, :-2]).square().mean()


class PPGPWVModel(nn.Module):
    """forward(batch) -> normalized target [B]; caller handles target units."""
    def __init__(self, knots, waveform_dropout=0.0):
        super().__init__()
        if not 0 <= waveform_dropout < 1:
            raise ValueError("waveform_dropout must be in [0,1)")
        self.waveform_dropout = float(waveform_dropout)
        self.h = GAM(knots)
        self.w = Wave()
        for m in self.w.modules():
            if isinstance(m, nn.Dropout):
                m.p = self.waveform_dropout
        self.wp = nn.Sequential(nn.Linear(64, 8), nn.Tanh())
        self.fusion = LocalAttention()

    def forward(self, batch, return_details=False):
        effects = self.h(batch["h"])
        out = self.w(batch["wave"], batch["duration"], batch["mask"], batch["quality"])
        w = self.wp(out["z"])
        prediction, attention = self.fusion(effects, out["local"], w, True)
        if return_details:
            return dict(prediction_normalized=prediction, attention=attention,
                        handcrafted_effects=effects, waveform_global=w,
                        waveform_local=out["local"])
        return prediction

    def loss(self, prediction, target_normalized, smoothness_weight=1e-3):
        if prediction.shape != target_normalized.shape:
            raise ValueError("prediction and target must both have shape [B]")
        supervised = F.huber_loss(prediction, target_normalized)
        smoothness = self.h.smoothness()
        return dict(loss=supervised + smoothness_weight * smoothness,
                    supervised=supervised, smoothness=smoothness)

    def parameter_groups(self, h_lr=3e-4, w_lr=3e-5, fusion_lr=1e-4):
        return [{"params": self.h.parameters(), "lr": h_lr},
                {"params": self.w.parameters(), "lr": w_lr},
                {"params": list(self.wp.parameters()) + list(self.fusion.parameters()),
                 "lr": fusion_lr}]
