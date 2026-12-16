import torch
import torch.nn as nn


class AdditiveAttention2D(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int):
        super().__init__()
        self.feature = nn.Linear(feature_dim, hidden_dim, bias=False)
        self.state = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, features, hidden, valid_widths=None):
        # features [B,H,W,C]; output spatially normalized alpha and context [B,C]
        energy = self.score(torch.tanh(self.feature(features) + self.state(hidden).unsqueeze(1).unsqueeze(1))).squeeze(-1)
        if valid_widths is not None:
            # Mask right-padding at the feature-map resolution.  Each encoder
            # column covers an input stride of eight pixels (ResNet layer2).
            valid_widths = valid_widths.to(device=energy.device, dtype=torch.long)
            feature_widths = torch.div(valid_widths + 7, 8, rounding_mode="floor").clamp_(1, energy.shape[2])
            x = torch.arange(energy.shape[2], device=energy.device)
            energy = energy.masked_fill(x.view(1, 1, -1) >= feature_widths.view(-1, 1, 1), torch.finfo(energy.dtype).min)
        alpha = torch.softmax(energy.flatten(1), dim=-1).view_as(energy)
        context = (features * alpha.unsqueeze(-1)).sum(dim=(1, 2))
        return context, alpha

