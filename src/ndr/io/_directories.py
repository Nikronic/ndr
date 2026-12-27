"""Generate per-run artifact directories."""

import os


def mkdir_multires_exp(base_image_path, base_loss_path, base_densities_path=None, base_weights_path=None,
                        base_slurm_path=None, experiment_id=None):
    """
    Create exp{some_string_counter} directory for each run

    :param base_image_path: Path to images (densities) dir
    :param base_loss_path: Path to losses (compliances) dir
    :param base_densities_path: Path to densities (saved as numpy) dir
    :param base_slurm_path: Path to slurm logs dir - currently IGNORED!
    :return: New path to exp{id} or slurm_id path
    """

    # TODO: add .npy densities

    if experiment_id is None:
        i = 1
        flag = True
        while flag:
            path = '{}exp{}'.format(base_image_path, i)
            if base_loss_path is not None:
                path_loss = '{}exp{}'.format(base_loss_path, i)
            if base_densities_path is not None:
                path_densities = '{}exp{}'.format(base_densities_path, i)
            if base_weights_path is not None:
                path_weights = '{}exp{}'.format(base_weights_path, i)

            # path_slurm = '{}exp{}'.format(base_slurm_path, i)
            if os.path.isdir(path):
                i += 1
            else:
                os.mkdir(path)
                if base_loss_path is not None:
                    os.mkdir(path_loss)
                if base_densities_path is not None:
                    os.mkdir(path_densities)
                if base_weights_path is not None:
                    os.mkdir(path_weights)

                flag = False
                return 'exp{}/'.format(i)
    else:
        path = '{}/{}/'.format(base_image_path, experiment_id)
        os.mkdir(path)
        if base_loss_path is not None:
            path_loss = '{}/{}/'.format(base_loss_path, experiment_id)
            os.mkdir(path_loss)
        if base_densities_path is not None:
            path_densities = '{}/{}/'.format(base_densities_path, experiment_id)
            os.mkdir(path_densities)
        if base_weights_path is not None:
            path_weights = '{}/{}/'.format(base_weights_path, experiment_id)
            os.mkdir(path_weights)

        # path_slurm = '{}/{}/'.format(base_slurm_path, experiment_id)
        # os.mkdir(path_slurm)
        return '{}/'.format(experiment_id)
