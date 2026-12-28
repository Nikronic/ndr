"""Experimental weight and activation operations for continual learning."""

import sys

import numpy as np
import torch


def forget_weights(model, rate, mode='orthogonal', mean=0, std=0.1, lb=-1., ub=1.,
                   n_neurons=256, embedding_size=256, constant_value=1e-2):
    """
    Forget weights of a network (all layers) given the percentage ``rate``
      and reinitialize them given distribution ``mode``

    :param  rate: Percentage of weights to be reinitilized
    :param mode: 1. 'orthogonal': Sampling reinitialized weights from linear orthogonal
                    (needs ``n_neurons`` and ``embedding_size``)
                 2. 'normal': Sampling reinitialized weights from normal (needs ``mean`` and ``std``)
                 3. 'uniform': Sampling reinitialized weights from uniform (needs ``lb``, ``ub``)
                 4. 'constant': Sampling reinitialized weights from a ``constant_value``
    """

    new_state_dict = {}  # type: ignore

    for k in model.state_dict().keys():
        weights = model.state_dict()[k]
        mask = torch.rand_like(weights) > rate
        mask_values = torch.empty(size=(int(mask.sum()), ))
        if torch.cuda.is_available():
            mask_values = mask_values.cuda()
        if len(mask.shape) > 1:  # weights
            if mode == 'orthogonal':
                gain = 1.0 * np.sqrt(max(n_neurons / embedding_size, 1))
                torch.nn.init.orthogonal_(mask_values.unsqueeze(0), gain=gain)
            elif mode == 'normal':
                torch.nn.init.normal_(mask_values, mean=mean, std=std)
            elif mode == 'uniform':
                torch.nn.init.uniform_(mask_values, a=lb, b=ub)
            elif mode == 'constant':
                torch.nn.init.constant_(mask_values, val=constant_value)
            else:
                raise NotImplementedError('Mode {} is invalid or has not been implemented yet!'.format(mode))
        else:  # biases
            torch.nn.init.constant_(mask_values, 0.0)
        weights[mask] = mask_values
        new_state_dict[k] = weights
    model.load_state_dict(new_state_dict)


def forget_activations(model, model_input, mode='dropout', rate=0.8):
    """
    Applies activation forgetting algorithms inplace given rate and its mode for given model
    Specificaly used for train_cl/train_pmr.py

    :param model: Current generator model (MLP)
    :param model_input: Inputs to the ``model`` (only used for ``gated_activations``)
    :param mode: Forgetting mode, either ``dropout`` or ``gated_activations``

    :return: None
    """

    # using model.eval for deactivating `dropout` will also deactivate `gated_activations`

    if mode == 'dropout':
        # TODO: it's not clean enough to add/remove dropouts dynamically here, so we just make sure dropouts are enabled
        # TODO: it is possible to easily change `rate` dynamically and it is fully readable. Extend this method to do that
        ## if using `dropout` helped at all.
        model.train()
    elif mode == 'gated_activations':
        model.register_gated_activations(model_input, rate=rate)
    else:
        raise ValueError('Activation forgetting "{}" does not exist! \n'.format(mode))

    sys.stderr.write('Activation forgetting "{} -> rate={}"  has been applied. \n'.format(mode, rate))
