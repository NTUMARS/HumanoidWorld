"""CPU geometry diagnostics for rejected planner paths; never author or approve a command."""
import numpy as np
from scipy.spatial.transform import Rotation


def minimum_world_clearance(spheres_world, obstacles, sphere_links):
    """Worst signed sphere/box clearance over path rows, using the request's world-frame cuboids.

    Spheres are (rows, spheres, 4) XYZ/radius. Disabled nonpositive-radius spheres are ignored.
    This is a diagnostic of the planner approximation, not native-mesh collision certification.
    """
    spheres = np.asarray(spheres_world, float)
    best = None
    for box in obstacles:
        w, x, y, z = box['quat_wxyz']
        rotation = Rotation.from_quat([x, y, z, w]).as_matrix()
        local = (spheres[..., :3] - np.asarray(box['center'])) @ rotation
        distance = np.abs(local) - np.asarray(box['dims']) / 2
        signed = (np.linalg.norm(np.maximum(distance, 0.), axis=-1)
                  + np.minimum(distance.max(axis=-1), 0.) - spheres[..., 3])
        signed = np.where(spheres[..., 3] > 0., signed, np.inf)
        row, sphere = np.unravel_index(np.argmin(signed), signed.shape)
        value = float(signed[row, sphere])
        if np.isfinite(value) and (best is None or value < best['clearance_m']):
            best = dict(clearance_m=value, obstacle=box['name'], link=sphere_links[sphere],
                        path_row=int(row), sphere_index=int(sphere),
                        sphere_center_world_m=spheres[row, sphere, :3].tolist())
    return best
