"""Convolutional design representation modules."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class Generator(nn.Module):
    def __init__(self, in_features, design, hidden_act=None, output_act=None, init_weights=None):
        """
        A Generator based on GAN approaches

        :param in_features: Number of random seed generated numbers
        :param design: Shape of final design variable (2D)
        :param hidden_act: activation function of hidden layers
        :param output_act: activation function of output layer
        :param init_weights: weight initialization method (default is ``__weight_init`` in case of ``None``)
        """
        super().__init__()

        self.in_features = in_features
        self.design = design
        if hidden_act is None:
            hidden_act = nn.Tanh()
        self.hidden_act = hidden_act
        self.output_act = output_act

        # currently works for 180x60 final design
        self.linear = nn.Linear(in_features, 4)
        self.conv_transpose1 = nn.ConvTranspose2d(4, 2, kernel_size=7, padding=2, stride=2)
        self.conv_transpose2 = nn.ConvTranspose2d(2, 1, kernel_size=4, padding=2, stride=2)

        if init_weights is None:
            self.apply(self.__init_weights)

        # a simple average filtering
        self.conv1 = nn.Conv2d(1, 1, 3, padding=1)
        with torch.no_grad():
            self.conv1.weight = nn.Parameter(torch.ones_like(self.conv1.weight) * (1/9))
            self.conv1.bias = nn.Parameter(torch.tensor([0.]))
            self.conv1.requires_grad = False



    def forward(self, coords):
        output = self.linear(coords)
        output = output.view(output.shape[0], output.shape[-1], self.design[0] // 4, self.design[1] // 4)
        output = self.conv_transpose1(output)
        output = self.hidden_act(self.conv_transpose2(output))
        output = self.conv1(output)
        return output

    @staticmethod
    def __init_weights(m):
        classname = m.__class__.__name__
        if classname.find('ConvTranspose2d') != -1:
            torch.nn.init.normal_(m.weight, 0.0, 0.02)
        elif classname.find('Linear') != -1:
            torch.nn.init.normal_(m.weight, 0.0, 0.02)
            torch.nn.init.zeros_(m.bias)


# Google's Generator
# https://github.com/google-research/neural-structural-optimization/blob/master/neural_structural_optimization/models.py
class CNNModel(nn.Module):
    def __init__(self,
                 gridDimension,
                 latent_size=128,
                 dense_channels=32,
                 resizes=(1, 2, 2, 2, 1),
                 conv_filters=(128, 64, 32, 16, 1),
                 offset_scale=10,
                 kernel_size=(5, 5),
                 dense_init_scale=1.0,
                 activation=nn.Tanh(),
                 ):
        """
        A generator based model which input is part of the parameters and generates a 2D single channel tensor out of latent
        vector beta as its input.

        :param gridDimension: Target output shape
        :param latent_size: Input beta shape
        :param resizes: Amount of rescale sizes for upsampling using F.interpolate
        :param conv_filters: Number of output channels for each convlutional layer
        :param offset_scale: Scale hyperparameter for ``AddOffset`` layers
        :param kernel_size: Kernel size of convolutional layers
        :param dense_init_scale: Scale for initialization of linear layers
        :param activation: Activation function of intermediate layers

        :return: A 2D tensor of (batch, 1, gridDimension[0], gridDimension[1])
        """

        super().__init__()


        if len(resizes) != len(conv_filters):
            raise ValueError('resizes and filters must be same size')

        self.dense_channels = dense_channels
        self.activation = activation
        self.resizes = resizes
        self.conv_filters = conv_filters
        self.offset_scale = offset_scale
        self.dense_init_scale = dense_init_scale
        self.latent_size = latent_size
        self.kernel_size = kernel_size

        total_resize = int(np.prod(resizes))
        self.h = gridDimension[0] // total_resize
        self.w = gridDimension[1] // total_resize

        n_filters = self.h * self.w * dense_channels
        self.n_filters = n_filters

        self.linear = nn.Linear(latent_size, n_filters)
        self.linear.apply(self.linear_orthogonal_initializer)

        self.conv = []
        self.conv.append(nn.Conv2d(dense_channels, self.conv_filters[0], kernel_size))
        for i in range(1, len(self.conv_filters)):
            self.conv.append(nn.Conv2d(self.conv_filters[i-1], self.conv_filters[i], kernel_size))
        self.conv = nn.ModuleList(self.conv)
        self.conv.apply(self.variance_scaling_initializer)

        self.add_offset = []
        self.compute_offset_bias_shapes()
        for i in range(len(self.offset_bias_shapes)):
            self.add_offset.append(AddOffset(input_shape=self.offset_bias_shapes[i], scale=self.offset_scale))
        self.add_offset = nn.ModuleList(self.add_offset)

    def forward(self, data):
        # data = data.clone().detach().requires_grad_(True)  # enable grad computation wrt input (eg make input trainable)
        data = self.linear(data)
        data = data.view(data.shape[0], self.dense_channels, self.h, self.w)

        for i, resize in enumerate(self.resizes):
            data = self.activation(data)
            data = F.interpolate(input=data, scale_factor=resize, mode='bilinear', align_corners=False)
            data = self.global_normalization(data)
            data = F.pad(data, pad=self.compute_same_padding(data.shape[-2:], self.kernel_size))
            data = self.conv[i](data)

            if self.offset_scale != 0:
                data = self.add_offset[i](data)
        data = data.squeeze(dim=0)
        return data


    def compute_same_padding(self, data_shape, kernel_shape=(5, 5)):
        """
        Computes amount of padding needed in each side of a 2D tensor based on tensorflow semantics

        :param data_shape: Shape of input data to be padded
        :param kernel_shape: Shape of 2D kernel for the given convolution layer over input data with shape ``data_shape``
        :return: Tuple of (left, right, top, bot) of ints as input args to ``F.pad()``
        """

        in_height, in_width = data_shape
        filter_height, filter_width = kernel_shape
        strides=(None,1,1)

        #The total padding applied along the height and width is computed as:
        if (in_height % strides[1] == 0):
            pad_along_height = max(filter_height - strides[1], 0)
        else:
            pad_along_height = max(filter_height - (in_height % strides[1]), 0)
        if (in_width % strides[2] == 0):
            pad_along_width = max(filter_width - strides[2], 0)
        else:
            pad_along_width = max(filter_width - (in_width % strides[2]), 0)

        # left, right, top, bottom for F.pad
        pad_top = pad_along_height // 2
        pad_bottom = pad_along_height - pad_top
        pad_left = pad_along_width // 2
        pad_right = pad_along_width - pad_left

        return (pad_left, pad_right, pad_top, pad_bottom)


    def compute_offset_bias_shapes(self):
        """
        Computes input shapes to be able to construct parameter bias with same shape of input to an ``AddOffset`` layer
          corresponding to ``self.conv`` layers

        Run this method before using model itself to first populate necessary layers with correct shapes or
          manually pass shapes by setting ``self.offset_bias_shapes`` which would be a complicated task manually.

        :param data: Input to the model
        """

        dummy_data = torch.randn(1, self.latent_size, )  # assume batch_sizes=1
        self.offset_bias_shapes = []

        with torch.no_grad():
            dummy_data = self.linear(dummy_data)
            dummy_data = dummy_data.view(1, self.dense_channels, self.h, self.w)
            for i in range(len(self.conv)):
                dummy_data = F.interpolate(input=dummy_data, scale_factor=self.resizes[i], mode='bilinear', align_corners=False)
                dummy_data = F.pad(dummy_data, pad=self.compute_same_padding(dummy_data.shape[-2:], self.kernel_size))
                dummy_data = self.conv[i](dummy_data)
                self.offset_bias_shapes.append(dummy_data.shape)


    def global_normalization(self, data, epsilon=1e-6):
        """
        Computes normalization over global tensor (rather than batch, e.g. dim=[1, 2, 3] in case of 4D tensor)

        :param epsilon: To prevent ``nan`` in ``torch.rsqrt``
        :return: Normalized input data
        """

        mean, variance = self.moments(data, dim=list(range(len(data.shape)))[1:])
        data = data - mean
        data = data * torch.rsqrt(variance + epsilon)
        return data


    @staticmethod
    def moments(data, dim):
        """
        Computes mean and then variance from obtained mean

        TF equivalent: tf.nn.moments

        :param dim: Reduce over dimensions (helps to achieve global normalization)
        :return: Mean and Variance of input data passed to ``global_normalization``
        """
        mean = torch.mean(data, dim=dim)
        # var = torch.sqrt((torch.sum((data-mean)**2))/torch.prod(torch.tensor(data.shape).float()))
        var = torch.var(data, dim=dim)
        return mean, var


    @staticmethod
    def variance_scaling_initializer(m):
        """
        Kaiming He init for conv2d layers (TF implementation is not He even though they claim it is, see ref #4)

        Please check:
        1. https://www.tensorflow.org/api_docs/python/tf/keras/initializers/HeNormal
        2. https://www.tensorflow.org/api_docs/python/tf/keras/initializers/VarianceScaling
        3. https://pytorch.org/docs/stable/nn.init.html
        4. https://stats.stackexchange.com/questions/484062/he-normal-keras-is-truncated-when-kaiming-normal-pytorch-is-not

        :param m: Module m (rec: use module.apply(this method))
        """
        classname = m.__class__.__name__
        if classname.find('Conv2d') != -1:
            torch.nn.init.kaiming_normal_(m.weight, 0.0, nonlinearity='sigmoid')  # TODO: error in scale of 5e4
            torch.nn.init.constant_(m.bias, 0.0)


    def linear_orthogonal_initializer(self, m):
        """
        Orthogonal init for linear layers

        Please check:
        2. https://www.tensorflow.org/api_docs/python/tf/keras/initializers/Orthogonal
        3. https://pytorch.org/docs/stable/nn.init.html

        :param m: Module m (rec: use module.apply(this method))
        """
        classname = m.__class__.__name__
        gain = self.dense_init_scale * np.sqrt(max(self.n_filters / self.latent_size, 1))
        if classname.find('Linear') != -1:
            torch.nn.init.orthogonal_(m.weight, gain=gain)  # gain is the same in tf and pt
            torch.nn.init.constant_(m.bias, 0.0)


class AddOffset(nn.Module):
    def __init__(self, input_shape, scale=1):
        """
        Offset layer which learns a weight with same shape of input which is scaled by a constant float ``scale``

        :param input_shape: Input shape to creates a weight matrix as the parameter with the same shape as input
        :param scale: Constant scale factor as the weight of parameter
        """

        super().__init__()
        self.scale = scale
        self.bias = nn.Parameter(torch.zeros(input_shape), requires_grad=True)

    def forward(self, data):
        return data + self.scale * self.bias
