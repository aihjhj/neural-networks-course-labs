"""Small temporal convolutional regressor for variable-duration spectrograms."""
import torch
from torch import nn
from torch.nn import functional as F


class StatisticalPooling(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in ('mean_var','mean'):
            raise ValueError(mode)
        self.mode = mode

    def forward(self, x, mask):
        count = mask.sum(1).clamp_min(1)
        mean = (x * mask).sum(1) / count
        if self.mode == 'mean':
            return mean
        var = ((x - mean[:, None]).square() * mask).sum(1) / count
        return torch.cat([mean, var], dim=1)


class AudioCNN(nn.Module):
    def __init__(self, mode, channels=16, dropout=.3):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(16, channels, 5, 2, 2),
            nn.Conv1d(channels, channels, 5, 2, 2),
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(channels) for _ in self.convs])
        self.pool = StatisticalPooling(mode)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(channels * (2 if mode=='mean_var' else 1), 2)

    def forward(self, x, lengths):
        if torch.any(lengths < 1) or torch.any(lengths > x.size(1)):
            raise ValueError('Invalid lengths')
        if self.training:
            x = F.dropout(x, p=.15, training=True)
        x = x * (torch.arange(x.size(1))[None,:,None] < lengths[:,None,None])
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x.transpose(1,2)).transpose(1,2)
            lengths = (lengths+1)//2
            mask = torch.arange(x.size(1))[None,:,None] < lengths[:,None,None]
            x = F.gelu(norm(x)) * mask
        return self.head(self.drop(self.pool(x, mask)))
