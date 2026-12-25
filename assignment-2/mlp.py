import torch
from torch import nn


def hinge_loss(scores, y):
    # calculates the hinge loss
    N = scores.shape[0]
    n_classes = scores.shape[1]
    # ret = 0
    # for i in range(N):
    #     sum_of_losses = 0
    #     for j in range(n_classes):
    #         if j == y[i]:
    #             continue
    #         sum_of_losses += max(0, 1 - scores[i][y[i]] + scores[i][j])
    #     ret += sum_of_losses/N
    # return ret/n_classes
    # Claude Code suggested I implemented hinge_loss() this way because it avoids slow Python loops
    rows = torch.arange(N, device=scores.device)
    correct_values = scores[rows, y][:, None]
    losses = torch.clamp(1-correct_values+scores, min=0)
    losses[rows, y] = 0
    return losses.sum()/(N*n_classes)


class MLP(nn.Module):
    # One hidden layer with ReLU

    def __init__(self, n_features, hidden):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden,10)
        )

    def forward(self, x):
        # x: (N, n_features), returns the scores: (N, 10)
        return self.layers(x)
