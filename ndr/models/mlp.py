"""Fourier-feature MLP shared by the trainer and legacy model callers."""

import numpy as np
import torch
from torch import nn

from .functional import fourier_features


class MLP(nn.Module):
    def __init__(self, in_features=2, out_features=1, n_neurons=256, n_layers=4,
                       embedding_size=256, scale=0, dropout_rate=-1, hidden_act=None, output_act=None, device=None):
        """
        A simple MLP (can be used for NeRF papers)

        :param in_features: Input dimension of domain (2D, 3D)
        :param out_features: Output dimension of output field such as displacement field(2D, 3D)
        :param n_neurons: number of hidden neurons in hidden layers
        :param n_layers: number of hidden layers
        :param embedding_size: Embedding size of positional encoding
        :param scale: Scale value in positional encoding
        :param dropout_rate: Whether or not to use dropout (if 0 < ``dropout_rate`` < 1)
        :param hidden_act: activation function of hidden layers
        :param output_act: activation function of output layer
        """
        super().__init__()

        self.embedding_size = embedding_size
        self.in_features = in_features
        self.n_neurons = n_neurons
        self.hooks_handles = []
        self.scale = scale
        frequencies = torch.normal(0, 1, size=(self.embedding_size, self.in_features)) * self.scale
        if device is None and torch.cuda.is_available():
            # Legacy callers move the network parameters separately.
            frequencies = frequencies.cuda()
        elif device is not None:
            frequencies = frequencies.to(device)
        # Preserve state_dict keys. Legacy checkpoints store B separately.
        self.register_buffer("B", frequencies, persistent=False)

        self.net = []

        if hidden_act is None:
            hidden_act = nn.ReLU()

        for i in range(n_layers):
            if i == 0:
                self.net.append(nn.Linear(embedding_size * 2, n_neurons))
                self.net.append(hidden_act)
                if dropout_rate > 0:
                    self.net.append(nn.Dropout(p=dropout_rate))
            elif i == n_layers - 1:
                if output_act is None:
                    self.net.append(nn.Linear(n_neurons, out_features))
                else:
                    self.net.append(nn.Linear(n_neurons, out_features))
                    self.net.append(output_act)
            else:
                self.net.append(nn.Linear(n_neurons, n_neurons))
                self.net.append(hidden_act)
                if dropout_rate > 0:
                    self.net.append(nn.Dropout(p=dropout_rate))

        self.net = nn.Sequential(*self.net)
        self.net.apply(self.linear_orthogonal_initializer)

    def forward(self, coords):
        return self.net(fourier_features(coords, self.B))

    def input_encoder(self, x, a, b):
        return fourier_features(x, b, amplitudes=a)

    def compute_new_posenc(self):
        bvals = 2. ** torch.linspace(0, self.scale, self.embedding_size//2) - 1.
        bvals = bvals.to(self.B.device)
        bvals = torch.stack([bvals, torch.zeros_like(bvals)], -1)
        bvals = torch.cat([bvals, torch.roll(bvals, 1, dims=-1)], 0) + 0
        avals = torch.ones((bvals.shape[0]))
        avals = avals.to(self.B.device)
        return avals, bvals

    def compute_gaussian_enc(self):
        bvals = torch.normal(mean=0., std=1., size=(self.embedding_size, self.in_features))
        avals = torch.ones((bvals.shape[0]))
        bvals = bvals.to(self.B.device)
        avals = avals.to(self.B.device)
        return avals, bvals

    def register_gated_activations(self, inputs, rate=0.5):
        """
        In case of Continual Learning with gated activations, we need to mask activations that are consistant for
          the entire of training using same task (resolution). This method register masks given percentage.

        :param inputs: Inputs to MLP
        :param rate: Percentage of zeroing out activations in each layer of MLP (float)
        """
        self.remove_forward_hooks()

        def change_act(mask):
            def hook_fn(module, inputs, activations):
                if module.training:
                    activations[mask] = 0
                return activations
            return hook_fn
        hooks_handles = []
        with torch.no_grad():
            x_proj = fourier_features(inputs, self.B)
            for layer in self.net[:-1]:
                if isinstance(layer, torch.nn.modules.linear.Linear):
                    x_proj = layer(x_proj)
                    mask = torch.rand_like(x_proj) > rate
                    hooks_handles.append(layer.register_forward_hook(change_act(mask)))
        self.hooks_handles = hooks_handles

    def remove_forward_hooks(self):
        if len(self.hooks_handles) > 0:
            for h in self.hooks_handles:
                h.remove()
            self.hooks_handles = []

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
