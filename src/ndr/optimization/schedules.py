"""Resolution and iteration schedules."""

import numpy as np


def prepare_resolutions(interval=5, start=0, end=10, order='ctf', repeat_res=1):
    """
    Prepare an array of changes in resolutions given interval and range.
    Resoluions to train with - all of them follow same ratio using ``domainCorners`` in ``top``.

    :param interval: Interval between each sampled resolution
    :param start: Smallest resolution
    :param end: Largest resolution
    :param order: 1. 'ctf': coarse-to-fine (increasing order)
                  2. 'ftc': fine-to-coarse (decreasing order)
                  3. 'bidirectional': Zigzag between coarse and fine [WIP]
                  4. 'random': A random order of resolutions
                  5. 'manual: An array of indices providing the order [WIP]
    :param repeat_res: Repeat each resolution n times while respecting ``order``
    :return: An array of changes that need to be added to a base resolution
    """

    resolutions = np.arange(start=start, stop=end) * interval
    resolutions = np.concatenate(tuple([resolutions] * repeat_res))

    if order == 'ctf':
        return np.concatenate([resolutions, np.array([resolutions[-1]])])
    elif order == 'ftc':
        return -np.concatenate([resolutions, np.array([0])])
    elif order == 'bidirectional':
        raise NotImplementedError('Not yet!')
    elif order == 'random':
        np.random.shuffle(resolutions)
        return resolutions
    elif order == 'manual':
        raise NotImplementedError('Not yet!')
    else:
        raise NotImplementedError('Mode does not exist or has not been implemented yet!')


def prepare_epoch_sizes(n_resolutions, start=500, end=2000, mode='constant', constant_value=1500):
    """
    Prepare an array of number of iterations (epochs) for each resolution

    :param n_resolutions: Number of resolutions in solver
    :param start: Smallest resolution - ignored when ``mode='constant'``
    :param end: Largest resolution - ignored when ``mode='constant'``
    :param constant_value: Constant iteration number - only used if ``mode='constant'``
    :param order: 1. 'constant': Constant number of iterations
                  2. 'linear_inc': Linearly increasing
                  3. 'linear_dec': Linearly decreasing
                  4. 'linear_abs': Linearly decrease, then increase to the same starting value
                  4. 'random': Uniformly random (does not make sense I know!)

    """

    if mode == 'constant':
        return [constant_value] * n_resolutions
    elif mode == 'linear_inc':
        return list(np.linspace(start=start, stop=end, num=n_resolutions, dtype=np.int))
    elif mode == 'linear_dec':
        return list(np.linspace(start=end, stop=start, num=n_resolutions, dtype=np.int))
    elif mode == 'linear_abs':
        dec = list(np.linspace(start=end, stop=start, num=n_resolutions, dtype=np.int))
        inc = list(np.linspace(start=start, stop=end, num=n_resolutions, dtype=np.int))
        if n_resolutions % 2 != 0:
            return list(np.concatenate([dec[::2], inc[:-2:2]]))
        else:
            return list(np.concatenate([dec[::2], inc[::2]]))
    elif mode == 'random':
        return list(np.random.uniform(low=start, high=end, size=(n_resolutions, )).astype(np.int))
    else:
        raise NotImplementedError('Mode does not exist or has not been implemented yet!')
