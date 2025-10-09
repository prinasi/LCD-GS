import torch
import torch.nn as nn


class DirectionalLocalAugmentation(nn.Module):
    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3+3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
            nn.Tanh()
        )
    
    def forward(self, rgb: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        delta = self.net(
            torch.cat([rgb, direction], dim=-1)  # [N, 6]
        )
        
        colors = rgb + delta
        return colors
