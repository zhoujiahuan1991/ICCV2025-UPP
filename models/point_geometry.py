"""Geometry helpers shared by the UPP training and downstream models."""

import torch
from torch import nn
from knn_cuda import KNN
from utils import misc

from .modules import index_points, square_distance


def pooling(knn_x_w, transform=None):
    """Max-pool neighbors in [B, G, K, C] and optionally normalize channels."""
    features = knn_x_w.max(dim=2).values
    if transform is not None:
        features = transform(features.transpose(1, 2)).transpose(1, 2)
    return features


def propagate(xyz1, xyz2, points1, points2, de_neighbors=64, dist_e=1e-8):
    """
    Input:
        xyz1: input points position data, [B, N, 3]
        xyz2: sampled input points position data, [B, S, 3]
        points1: input points data, [B, N, D']
        points2: input points data, [B, S, D'']
    Return:
        new_points: upsampled points data, [B, N, D''']
    """

    B, N, C = xyz1.shape
    _, S, _ = xyz2.shape

    dists = square_distance(xyz1, xyz2)
    dists, idx = dists.sort(dim=-1)
    dists, idx = dists[:, :, :de_neighbors], idx[:, :, :de_neighbors]  # [B, N, S]

    dist_recip = 1.0 / (dists + dist_e)
    norm = torch.sum(dist_recip, dim=2, keepdim=True)
    weight = dist_recip / norm
    weight = weight.view(B, N, -1, 1)
    interpolated_points = torch.sum(index_points(points2, idx) * weight, dim=2)#B, N, 6, C->B,N,C

    new_points = points1+0.3*interpolated_points # B,N,C

    return new_points


class Group(nn.Module):  # FPS + KNN
    def __init__(self, num_group, group_size):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        self.knn = KNN(k=self.group_size, transpose_mode=True)

    def forward(self, xyz, require_index=False, gather_idx=False):
        '''
            input: B N 3
            ---------------------------
            output: B G M 3
            center : B G 3
        '''
        batch_size, num_points, _ = xyz.shape
        # fps the centers out
        center,center_idx = misc.fps(xyz, self.num_group) # B G 3
        # knn to get the neighborhood
        _, idx = self.knn(xyz, center) # B G M
        assert idx.size(1) == self.num_group
        assert idx.size(2) == self.group_size
        if not gather_idx:
            idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
            idx = idx + idx_base
            idx = idx.view(-1)

            center_idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1) * num_points
            center_idx = center_idx + center_idx_base
            center_idx = center_idx.view(-1)

            neighborhood = xyz.view(batch_size * num_points, -1)[idx, :]
            neighborhood = neighborhood.view(batch_size, self.num_group, self.group_size, 3).contiguous()
        else:
            neighborhood = torch.gather(xyz, 1, idx.reshape(batch_size, -1, 1).expand(-1,-1,3))
            neighborhood = neighborhood.view(batch_size, self.num_group, self.group_size, 3).contiguous()
            center_idx = center_idx.long()
        # normalize
        neighborhood = neighborhood - center.unsqueeze(2)
        if require_index:
            return neighborhood, center, idx, center_idx
        else:
            return neighborhood, center
