"""Apply and schedule a group of density filters."""

import sys

from .modules import GaussianSmoothingFilter, ProjectionFilter, SmoothingFilter


def apply_filters_group(x, filters, configs):
    """
    Applies a group of ``filters`` on given input ``x`` w.r.t. given ``configs``

    :param x: Input `x` (2D)
    :param filters: A list of filters which have ``forward`` method implemented
    :param configs: A dicitonary of configs for whether or not to use a filter
    :return: Filtered input ``x``
    """
    projection_filter = configs['projection_filter']
    smoothing_filter = configs['smoothing_filter']
    gaussian_filter = configs['gaussian_filter']

    for filt in filters:
        if isinstance(filt, ProjectionFilter):
            if projection_filter:
                x = filt(x)
        if isinstance(filt, SmoothingFilter):
            if smoothing_filter:
                x = filt(x)
        if isinstance(filt, GaussianSmoothingFilter):
            if gaussian_filter:
                x = filt(x)
    return x

def update_adaptive_filtering(iteration, filters, configs):
    """
    Updates ``*_init`` value of each given filter in ``filters`` by ``*_scaler`` every ``*_interval`` iteration given by
      the ``configs`` dictionary (inplace operation).

    :param iteration: Current iteration to compare with ``*_interval``
    :param filters: A list of filters which have ``__call__`` implemented
    :param configs: A dicitonary of configs which contains ``*_interval`` and ``*_scaler``
    :return: None
    """
    beta_interval = configs['beta_interval']
    beta_scaler = configs['beta_scaler']
    radius_interval = configs['radius_interval']
    radius_scaler = configs['radius_scaler']
    sigma_interval = configs['sigma_interval']
    sigma_scaler = configs['sigma_scaler']

    for filt in filters:
        if isinstance(filt, ProjectionFilter):
            if (iteration % beta_interval) == 0 and (iteration != 0):
                filt.update_params(scaler=beta_scaler)
                if beta_scaler != 1:
                    sys.stderr.write(" Update -> Projection Filter       (beta={:0.2f})\n".format(filt.beta.item()))
        if isinstance(filt, SmoothingFilter):
            if (iteration % radius_interval) == 0 and (iteration != 0):
                filt.update_params(scaler=radius_scaler)
                if radius_scaler != 1:
                    sys.stderr.write(" Update -> Smoothing Filter       (radius={:0.2f})\n".format(filt.radius))
        if isinstance(filt, GaussianSmoothingFilter):
            if (iteration % sigma_interval) == 0 and (iteration != 0):
                filt.update_params(scaler=sigma_scaler)
                if sigma_scaler != 1:
                    sys.stderr.write(" Update -> Gaussian Smoothing Filter       (sigma={:0.2f})\n".format(filt.sigma))

def reset_adaptive_filtering(filters, configs):
    """
    Reset filters to their initial state provided with ``configs`` dictionary

    :param filters: A list of filters object with method ``reset_params(args)``
    :param configs: A dictionary of configs for adaptive filtering (only ``*_init`` values are needed)
    :return: None
    """

    beta_init = configs['beta_init']
    radius_init = configs['radius_init']
    sigma_init = configs['sigma_init']

    for filt in filters:
        if isinstance(filt, ProjectionFilter):
            filt.reset_params(beta=beta_init)
        if isinstance(filt, SmoothingFilter):
            filt.reset_params(radius=radius_init)
        if isinstance(filt, GaussianSmoothingFilter):
            filt.reset_params(sigma=sigma_init)
    sys.stderr.write('Adaptive filtering has been reset to their defaults. \n')
