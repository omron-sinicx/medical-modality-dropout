#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


import torch
from torch import Tensor
from typing import Optional
from abc import ABC
import numpy as np
import scipy.stats as st
import torch.nn as nn


class GradientCrossCorrelationLoss(torch.nn.Module):

    def __init__(
            self,
            n_channels: int,
            grad_kernel='sobel',
            gauss_sigma=-1,
            gauss_truncate=4.,
            corr_type: str = 'z',
            reduction='mean',
            eps=1e-8,
    ):
        super(GradientCrossCorrelationLoss, self).__init__()
        self.grad_kernel = grad_kernel
        self.gauss_sigma = gauss_sigma
        self.gauss_truncate = gauss_truncate
        self.eps = eps

        self._n_channels = n_channels
        self._grad_ksize = 3

        # setup gradient kernels
        self.grad_conv_x = nn.Conv2d(
            self._n_channels, self._n_channels, self._grad_ksize)
        self.grad_conv_y = nn.Conv2d(
            self._n_channels, self._n_channels, self._grad_ksize)
        self._initialize_grad_conv_weight()

        # setup a Gaussian kernel
        self.gauss_ksize = None
        self.gauss_conv = None

        if self.gauss_sigma > 0:
            self.gauss_ksize = self._gaussian_ksize(
                gauss_sigma, gauss_truncate)
            self.gauss_conv = nn.Conv2d(
                self._n_channels, self._n_channels, self.gauss_ksize)
            self._initialize_gauss_conv_weight()

        if corr_type in ['z', 'pcc']:
            self._corr = ZCrossCorrelation(eps=self.eps)
        elif corr_type in ['icc']:
            self._corr = IntraClassCorrelation(eps=self.eps)
        else:
            raise NotImplementedError(corr_type + ' is not implemented')

        if reduction == 'mean':
            self._aggregation = torch.mean
        elif reduction == 'sum':
            self._aggregation = torch.sum
        else:
            assert reduction == 'none'
            self._aggregation = nn.Identity()

        self.requires_grad_(False)

    def _get_gaussian_kernel(self, in_channels, out_channels):

        kernel_2d = self._gaussian_kernel(self.gauss_sigma)
        kernel_4d = np.zeros(
            (in_channels, out_channels, self.gauss_ksize, self.gauss_ksize),
            np.float32,
        )
        kernel_4d[range(in_channels), range(out_channels), :, :] = kernel_2d

        return torch.from_numpy(kernel_4d).float()

    def _get_grad_x_kernel(self, in_channels, out_channels):

        kernel_2d = self._gradient_kernel(self.grad_kernel)
        kernel_4d = np.zeros(
            (in_channels, out_channels, self._grad_ksize, self._grad_ksize),
            np.float32,
        )
        kernel_4d[range(in_channels), range(out_channels), :, :] = kernel_2d

        return torch.from_numpy(kernel_4d).float()

    def _get_grad_y_kernel(self, in_channels, out_channels):

        kernel_2d = self._gradient_kernel(self.grad_kernel).T  # NOTE: transposed
        kernel_4d = np.zeros(
            (in_channels, out_channels, self._grad_ksize, self._grad_ksize),
            np.float32,
        )
        kernel_4d[range(in_channels), range(out_channels), :, :] = kernel_2d

        return torch.from_numpy(kernel_4d).float()

    def _initialize_gauss_conv_weight(self):

        self.gauss_conv.weight.data.zero_()
        if self.gauss_conv.bias is not None:
            self.gauss_conv.bias.data.zero_()

        self.gauss_conv.weight.data.copy_(self._get_gaussian_kernel(self._n_channels, self._n_channels))

        # freeze trainable parameters
        self.gauss_conv.weight.requires_grad = False
        self.gauss_conv.bias.requires_grad = False

    def _initialize_grad_conv_weight(self):

        self.grad_conv_x.weight.data.zero_()
        if self.grad_conv_x.bias is not None:
            self.grad_conv_x.bias.data.zero_()

        self.grad_conv_y.weight.data.zero_()
        if self.grad_conv_y.bias is not None:
            self.grad_conv_y.bias.data.zero_()

        self.grad_conv_x.weight.data.copy_(self._get_grad_x_kernel(self._n_channels, self._n_channels))
        self.grad_conv_y.weight.data.copy_(self._get_grad_y_kernel(self._n_channels, self._n_channels))

        # freeze trainable parameters
        self.grad_conv_x.weight.requires_grad = False
        self.grad_conv_x.bias.requires_grad = False

        self.grad_conv_y.weight.requires_grad = False
        self.grad_conv_y.bias.requires_grad = False

    def _gradient_magnitude_x(self, x):

        grad_x = self.grad_conv_x(x)

        return torch.abs(grad_x)

    def _gradient_magnitude_y(self, x):

        grad_y = self.grad_conv_y(x)

        return torch.abs(grad_y)

    def _gradient_correlation_x(self, x, y) -> torch.Tensor:
        x_grad = self._gradient_magnitude_x(x)  # (B, C, H, W)
        y_grad = self._gradient_magnitude_x(y) # (B, C, H, W)

        x_grad = torch.flatten(x_grad, start_dim=2)
        y_grad = torch.flatten(y_grad, start_dim=2)

        return self._corr(x_grad, y_grad, dim=-1)

    def _gradient_correlation_y(self, x, y) -> torch.Tensor:
        x_grad = self._gradient_magnitude_y(x)  # (B, C, H, W)
        y_grad = self._gradient_magnitude_y(y)  # (B, C, H, W)

        x_grad = torch.flatten(x_grad, start_dim=2)
        y_grad = torch.flatten(y_grad, start_dim=2)

        return self._corr(x_grad, y_grad, dim=-1)

    def _standard_forward(self, x, y):
        if callable(self.gauss_conv):
            x = self.gauss_conv(x)
            y = self.gauss_conv(y)

        gc_x = self._gradient_correlation_x(x, y)
        gc_y = self._gradient_correlation_y(x, y)
        loss = 1. - 0.5 * (gc_x + gc_y)  # (B, C)
        return loss

    def forward(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
    ) -> torch.Tensor:
        loss = self._standard_forward(x, y)
        return self._aggregation(loss)


    @staticmethod
    def _gradient_kernel(method):
        if method == 'roberts':
            kernel_2d = np.array([[0, 0, 0], [-1, 0, +1], [0, 0, 0]])
        elif method == 'sobel':
            kernel_2d = np.array([[-1, 0, +1], [-2, 0, +2], [-1, 0, +1]])
        elif method == 'prewitt':
            kernel_2d = np.array([[-1, 0, +1], [-1, 0, +1], [-1, 0, +1]])
        elif method == 'isotropic':
            kernel_2d = np.array([[-1, 0, +1], [-np.sqrt(2), 0, +np.sqrt(2)], [-1, 0, +1]])
        else:
            raise ValueError('unsupported method (got {})'.format(method))

        return kernel_2d

    @classmethod
    def _gaussian_kernel(cls, sigma, truncate=4.0):
        # make the kernel size equal to truncate standard deviation
        kernel_size = cls._gaussian_ksize(sigma, truncate)
        interval = (2. * sigma + 1.) / kernel_size
        x = np.linspace(-sigma - interval / 2., sigma + interval / 2., kernel_size + 1)
        kernel_1d = np.diff(st.norm.cdf(x))
        kernel_2d = np.sqrt(np.outer(kernel_1d, kernel_1d))
        kernel_2d /= np.sum(kernel_2d)

        return kernel_2d

    @staticmethod
    def _gaussian_ksize(sigma, truncate):
        return int(2. * truncate * sigma + 0.5)


class BaseCorrelation(ABC, torch.nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    @staticmethod
    def _get_normalized_vectors(
            x: Tensor,
            y: Tensor,
            dim: int,
            mask: Optional[Tensor] = None,
    ):
        if mask is not None:
            mask_ = mask.to(x.dtype)
            n = torch.sum(mask_, dim=dim, keepdim=True).clamp_(
                2, None)
            x = x.clone()
            y = y.clone()
            x[mask] = 0.
            y[mask] = 0.
            x_mean = torch.sum(torch.div(x, n), dim=dim, keepdim=True)
            y_mean = torch.sum(torch.div(y, n), dim=dim, keepdim=True)
        else:
            x_mean = torch.mean(x, dim=dim, keepdim=True)
            y_mean = torch.mean(y, dim=dim, keepdim=True)

        mean_total = 0.5 * x_mean + 0.5 * y_mean

        x_zero_mean = x - mean_total
        y_zero_mean = y - mean_total

        if mask is not None:
            x_zero_mean[mask] = 0.
            y_zero_mean[mask] = 0.

        return x_zero_mean, y_zero_mean


class ZCrossCorrelation(BaseCorrelation):
    def forward(
            self,
            x: Tensor,
            y: Tensor,
            dim: int,
            mask: Optional[Tensor] = None,
    ) -> Tensor:
        x_zero_mean, y_zero_mean = (
            self._get_normalized_vectors(x, y, dim, mask))
        x_norm = torch.linalg.vector_norm(
            x_zero_mean, dim=dim, keepdim=True)  # (B, C, 1)
        y_norm = torch.linalg.vector_norm(
            y_zero_mean, dim=dim, keepdim=True)  # (B, C, 1)

        denominator = torch.mul(x_norm, y_norm)

        corr = torch.sum(
            torch.div(
                torch.mul(x_zero_mean, y_zero_mean),
                (denominator + self.eps)
            ),
            dim=dim,
        )
        return corr  # (B, C)


class IntraClassCorrelation(BaseCorrelation):

    def forward(
            self,
            x: Tensor,
            y: Tensor,
            dim: int,
            mask: Optional[Tensor] = None,
    ) -> Tensor:
        x_zero_mean, y_zero_mean = (
            self._get_normalized_vectors(x, y, dim, mask))
        denominator_t1 = torch.sum(
            torch.square(x_zero_mean), dim=dim, keepdim=True)
        denominator_t2 = torch.sum(
            torch.square(y_zero_mean), dim=dim, keepdim=True)
        denominator = denominator_t1 + denominator_t2
        corr = 2. * torch.sum(
            torch.div(
                torch.mul(x_zero_mean, y_zero_mean),
                (denominator + self.eps),
            ),
            dim=dim,
        )
        return corr
