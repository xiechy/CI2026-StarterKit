#!/bin/env python
# -*- coding: utf-8 -*-
#
# Built for the CI 2026 hackathon starter kit

# System modules
from typing import Dict, Any

# External modules
import torch

# Internal modules
from starter_kit.model import BaseModel
from starter_kit.layers import InputNormalisation
from .mlp import _normalisation_mean, _normalisation_std


class ResidualBlock(torch.nn.Module):
    r'''
    Lightweight residual block used by the CNN baseline.
    '''

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = torch.nn.Conv2d(
            channels, channels, kernel_size=3, padding=1
        )
        self.norm1 = torch.nn.BatchNorm2d(channels)
        self.act1 = torch.nn.SiLU()
        self.conv2 = torch.nn.Conv2d(
            channels, channels, kernel_size=3, padding=1
        )
        self.norm2 = torch.nn.BatchNorm2d(channels)
        self.act2 = torch.nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = x + residual
        x = self.act2(x)
        return x


class CNNNetwork(torch.nn.Module):
    r'''
    Convolutional baseline that predicts cloud cover on the 64x64 grid.

    The network uses the same 30-channel input representation as the MLP
    baseline (28 pressure-level channels + 2 auxiliary channels).
    '''

    def __init__(
            self,
            input_dim: int = 30,
            hidden_dim: int = 128,
            n_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.normalisation = InputNormalisation(
            mean=torch.tensor(_normalisation_mean).reshape(-1, 1, 1),
            std=torch.tensor(_normalisation_std).reshape(-1, 1, 1),
        )
        self.stem = torch.nn.Sequential(
            torch.nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(hidden_dim),
            torch.nn.SiLU(),
        )
        self.blocks = torch.nn.Sequential(*[
            ResidualBlock(hidden_dim) for _ in range(n_blocks)
        ])
        self.head = torch.nn.Conv2d(hidden_dim, 1, kernel_size=1)
        torch.nn.init.normal_(self.head.weight, std=1e-6)
        torch.nn.init.constant_(self.head.bias, 0.5)

    def forward(
            self,
            input_level: torch.Tensor,
            input_auxiliary: torch.Tensor
    ) -> torch.Tensor:
        flattened_input_level = input_level.reshape(
            input_level.shape[0], -1, *input_level.shape[-2:]
        )
        sliced_auxiliary = input_auxiliary[:, :2]
        cnn_input = torch.cat([flattened_input_level, sliced_auxiliary], dim=1)
        cnn_input = self.normalisation(cnn_input)

        feature_map = self.stem(cnn_input)
        feature_map = self.blocks(feature_map)
        prediction = self.head(feature_map)
        return prediction


class CNNModel(BaseModel):
    r'''
    Training wrapper for the CNN baseline.
    '''

    def estimate_loss(
            self,
            batch: Dict[str, torch.Tensor]
    ) -> Dict[str, Any]:
        prediction = self.network(
            input_level=batch["input_level"],
            input_auxiliary=batch["input_auxiliary"]
        )
        prediction = prediction.clamp(0., 1.)
        loss = (prediction - batch["target"]).abs()
        loss = loss * self.lat_weights
        loss = loss.mean()
        return {"loss": loss, "prediction": prediction}

    def estimate_auxiliary_loss(
            self,
            batch: Dict[str, torch.Tensor],
            outputs: Dict[str, Any]
    ) -> Dict[str, Any]:
        mse = (outputs["prediction"] - batch["target"]).pow(2)
        mse = (mse * self.lat_weights).mean()
        prediction_bool = (outputs["prediction"] > 0.5).float()
        target_bool = (batch["target"] > 0.5).float()
        accuracy = (prediction_bool == target_bool).float()
        accuracy = (accuracy * self.lat_weights).mean()
        return {"mse": mse, "accuracy": accuracy}
