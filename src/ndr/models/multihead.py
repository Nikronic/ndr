"""Fourier-feature networks with multiple output heads."""

import numpy as np
import torch
from torch import nn

from .mlp import MLP


class MultiHeadedMLP(nn.Module):
    def __init__(self, in_features=2, out_features=1, n_neurons=256, n_layers=4, embedding_size=256, n_heads=10):
        """
        A Multi Headed MLP (can be used for Continual Learning)

        :param in_features: Input dimension of domain (2D, 3D)
        :param out_features: Output dimension of output field such as displacement field(2D, 3D)
        :param n_neurons: number of hidden neurons in hidden layers
        :param n_layers: number of hidden layers
        :param embedding_size: Embedding size of positional encoding
        :param n_heads: Number of heads for final output (specificly for continal learning)
        :param output_act: activation function of output layer
        """
        super().__init__()

        self.n_neurons = n_neurons
        self.embedding_size = embedding_size
        self.old_scale = 1.

        self.base_model = MLP(in_features=in_features, out_features=out_features, n_neurons=n_neurons,
                              n_layers=n_layers, embedding_size=embedding_size, scale=self.old_scale,
                              hidden_act=nn.ReLU())
        self.base_model.net = self.base_model.net[:-1]

        # for each we create a linear to number of desired outputs
        heads = []
        for i in range(n_heads):
            heads.append(nn.Linear(in_features=n_neurons, out_features=out_features))
        self.heads = nn.ModuleList(heads)
        self.heads.apply(self.linear_orthogonal_initializer)

    def forward(self, coords, head_idx):
        out = self.base_model(coords)
        out = self.heads[head_idx](out)
        return out

    def change_scale_value(self, scale):
        """
        Changes the ``scale`` value of Fourier feature embedding.
        Will be used to update ``scale`` as the task value for each head.

        :param scale: New scale for Fourier feature embeddings in NeRF based MLP
        """
        self.base_model.B = self.base_model.B / self.old_scale * scale
        self.old_scale = scale

    def linear_orthogonal_initializer(self, m):
        """
        Orthogonal init for linear layers

        Please check:
        2. https://www.tensorflow.org/api_docs/python/tf/keras/initializers/Orthogonal
        3. https://pytorch.org/docs/stable/nn.init.html

        :param m: Module m (rec: use module.apply(this method))
        """
        classname = m.__class__.__name__
        gain = 1.0 * np.sqrt(max(self.n_neurons / self.embedding_size, 1))
        if classname.find('Linear') != -1:
            torch.nn.init.orthogonal_(m.weight, gain=gain)  # gain is the same in tf and pt
            torch.nn.init.constant_(m.bias, 0.0)


# try to follow pytorch pattern instead of Julia
# https://github.com/eriklindernoren/PyTorch-GAN/blob/master/implementations/gan/gan.py
