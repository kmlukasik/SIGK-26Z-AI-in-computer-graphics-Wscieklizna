# Scene description shared by the renderer and by the training code (no OpenGL needed here).
# The camera is fixed (the same values as in phong_window.py of the task).
import numpy as np

CAMERA_POSITION = np.array([5.0, 5.0, 15.0])
CAMERA_TARGET = np.array([0.0, 0.0, 0.0])
CAMERA_UP = np.array([0.0, 1.0, 0.0])
FOV_DEGREES = 45.0                  # vertical field of view
IMAGE_SIZE = 128
SPHERE_RADIUS = 1.0                 # radius of sphere.obj

POSITION_RANGE = 20.0               # position of the sphere and of the light: each coordinate from -20 to 20
MIN_DEPTH, MAX_DEPTH = 3.0, 25.0    # allowed distance of the sphere from the camera (along the view direction)
LIGHT_MIN_DISTANCE = SPHERE_RADIUS + 1.0   # the light is never inside (or touching) the sphere

# camera axes: forward, right, up
_forward = (CAMERA_TARGET - CAMERA_POSITION) / np.linalg.norm(CAMERA_TARGET - CAMERA_POSITION)
_right = np.cross(_forward, CAMERA_UP)
_right /= np.linalg.norm(_right)
_up = np.cross(_right, _forward)
_tan_half_fov = np.tan(np.radians(FOV_DEGREES) / 2)


def project_sphere(position):
    """Where does the sphere appear in the image?

    Returns: x and y of the center in pixels (y counted from the top), radius in pixels, depth (distance along the view).
    """
    rel = np.asarray(position, dtype=float) - CAMERA_POSITION
    depth = rel @ _forward
    ndc_x = (rel @ _right) / (depth * _tan_half_fov)       # -1 ... 1 = left ... right edge of the image
    ndc_y = (rel @ _up) / (depth * _tan_half_fov)          # -1 ... 1 = bottom ... top edge
    radius_ndc = SPHERE_RADIUS / (depth * _tan_half_fov)
    half = IMAGE_SIZE / 2
    return half + ndc_x * half, half - ndc_y * half, radius_ndc * half, depth


def is_visible(position):
    # the whole sphere is inside the image and at a reasonable distance from the camera
    x, y, r, depth = project_sphere(position)
    margin = r + 1.0                                # 1 pixel of free space around the sphere
    return (MIN_DEPTH <= depth <= MAX_DEPTH) and (margin <= x <= IMAGE_SIZE - margin) and (margin <= y <= IMAGE_SIZE - margin)


def sample_scene(rng):
    # sphere position: uniform in the cube <-20, 20>^3, but only positions where the sphere is visible are kept
    while True:
        position = rng.uniform(-POSITION_RANGE, POSITION_RANGE, 3)
        if is_visible(position):
            break
    # light position: uniform in the cube, but not inside the sphere
    while True:
        light = rng.uniform(-POSITION_RANGE, POSITION_RANGE, 3)
        if np.linalg.norm(light - position) > LIGHT_MIN_DISTANCE:
            break
    return {
        'position': position,
        'diffuse': rng.integers(0, 256, 3),       # 0 ... 255 for every component
        'shininess': rng.uniform(3, 20),
        'light': light,
    }
