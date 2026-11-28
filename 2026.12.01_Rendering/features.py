# What the network gets as input. We do not give it the raw parameters, but numbers that are easier to use
# (hint 1 of the task: write the parameters in a different, relative way).
#
#   1. where the sphere is in the image (center and radius in pixels) and how far it is from the camera,
#   2. where the light is RELATIVE TO THE SPHERE, written in the axes of the camera (right, up, forward),
#   3. the diffuse color of the sphere and the shininess,
#   4. for every pixel: its position relative to the center of the sphere, in units of the sphere radius.
import numpy as np

import scene

N_VALUES = 11            # length of the vector from condition_vector()
MAP_CLIP = 3.0           # pixels farther than 3 radii from the center are treated the same


def condition_vector(sphere, diffuse, shininess, light):
    cx, cy, radius_px, depth = scene.project_sphere(sphere)

    # direction from the sphere to the light, in the axes of the camera
    rel = np.asarray(light, dtype=float) - np.asarray(sphere, dtype=float)
    light_cam = np.array([rel @ scene._right, rel @ scene._up, rel @ scene._forward]) / (2 * scene.POSITION_RANGE)

    values = [
        cx / scene.IMAGE_SIZE,                   # center of the sphere in the image, 0 ... 1
        cy / scene.IMAGE_SIZE,
        radius_px / 24.0,                        # apparent radius (6 ... 23 px)
        depth / scene.MAX_DEPTH,                 # distance from the camera, 0 ... 1
        *light_cam,                              # about -1 ... 1
        *(np.asarray(diffuse, dtype=float) / 255.0),
        (shininess - 3.0) / 17.0,                # shininess 3 ... 20 -> 0 ... 1
    ]
    return np.array(values, dtype=np.float32)


def relative_maps(sphere):
    # 3 maps (3, H, W): dx, dy (position relative to the center, in radii) and d (distance from the center)
    cx, cy, radius_px, _ = scene.project_sphere(sphere)
    coords = np.arange(scene.IMAGE_SIZE) + 0.5                    # pixel centers
    dx = (coords[None, :] - cx) / radius_px                       # x grows to the right
    dy = (coords[:, None] - cy) / radius_px                       # y grows downwards
    dx, dy = np.broadcast_arrays(dx, dy)
    d = np.sqrt(dx ** 2 + dy ** 2)
    maps = np.stack([dx, dy, d]) 
    return (np.clip(maps, -MAP_CLIP, MAP_CLIP) / MAP_CLIP).astype(np.float32)
