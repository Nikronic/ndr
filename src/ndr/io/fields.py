"""Write densities and read volumetric fields."""

from datetime import datetime
import os
import sys

import numpy as np
import torch
from pyevtk.hl import gridToVTK

from ..fem.solver import prepare_bindings
from .density import write_legacy_density


def save_densities(density, gridDimensions, title, save=False, prediciton=True, path=None):
    if not save:
        return
    path = "tmp/" if path is None else path
    if prediciton and os.path.isfile(path + title + "_pred.npy"):
        title += str(int(datetime.timestamp(datetime.now())))
    suffix = "_pred" if prediciton else "_gt"
    output = path + title + suffix
    if len(gridDimensions) == 2:
        if isinstance(density, torch.Tensor):
            density = density.detach().cpu().numpy()
        write_legacy_density(output + ".npy", density, gridDimensions)
    else:
        writer = _mesh_bindings().MSHFieldWriter(output + ".mesh", *density.getMesh())
        writer.addField("density", density.getDensities())


def save_for_interactive_vis(density, grid_dimensions, title,  visualize, path):
    """
    Save a VTR object (conversion of 3D numpy array to VTK compatible object) to be visualized in ParaView

    density: Density field in numpy ``ndarray`` or PyTorch ``Tensor`` or pyVoxelFEM ``TensorProductSimulator``
    grid_dimensions: Grid size of the density field from ``tps``
    title: Title of the object to be saved
    visualize: Whether to save the file or not
    path: The path that file will be saved at
    """

    if visualize:
        if isinstance(density, torch.Tensor):
            density = density.detach().cpu().numpy()
        elif isinstance(density, np.ndarray):
            pass
        elif hasattr(density, 'getDensities'):  # pyVoxelFEM.TensorProductSimulator
            density = density.getDensities()
        else:
            raise TypeError('Datatype "{}" not understood.\n'.format(type(density)))

        density = density.reshape(grid_dimensions)
        x = np.arange(density.shape[0]+1)
        y = np.arange(density.shape[1]+1)
        if len(grid_dimensions) == 2:
            density = density[:, :, None]
            z = np.array([0])
        else:
            z = np.arange(density.shape[2]+1)
        gridToVTK(path + title, x, y, z, cellData={'data': density.copy()})
        sys.stderr.write('{}.vtr has been saved to {}.\n'.format(title, path))


def load_ct(path, shape, interpolate_size=None):
    """
    Load CT files given n files as n slices in z dimension which each slice will be reshaped to ``shape`` and
      the z dimension will be resized (interpolation) to match the ``interpolate_size``

    :param path: path to folder contraining all binary (16-bit) slices of CT scan
    :param shape: shape of the overall CT scan file
    :param ratio: interpolation size target
    """

    slices = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
    n_slices = len(slices)

    x = np.zeros((shape[0], shape[1], n_slices))
    for idx, s in enumerate(slices):
        with open('{}/{}'.format(path, s), 'rb') as f:
            data = np.frombuffer(f.read(), dtype='>u2')
            x[:, :, idx] = data.reshape(shape)

    # interpolate to respect voxel aspect ratio
    x = torch.from_numpy(x).float()
    if interpolate_size is not None:
        x = x.unsqueeze_(0).unsqueeze_(0)
        x = torch.nn.functional.interpolate(input=x, size=(interpolate_size[0], interpolate_size[1], n_slices),
                                            mode='trilinear', align_corners=True)
        x = x.squeeze_(0).squeeze_(0)
    x = x.clamp_(0., 1.)
    return x

    # save_for_interactive_vis(z, (128, 128, 361), 'test', True, 'tmp/')

def _mesh_bindings():
    prepare_bindings()
    from MeshFEM import mesh

    return mesh


def load_mesh(path, shape):
    gt_mesh = _mesh_bindings().MSHFieldParser3(mshPath=path)
    density = gt_mesh.scalarField('density')  # flattened densities
    density = density.reshape(shape).astype(np.float32)
    density = torch.as_tensor(density)
    return density
