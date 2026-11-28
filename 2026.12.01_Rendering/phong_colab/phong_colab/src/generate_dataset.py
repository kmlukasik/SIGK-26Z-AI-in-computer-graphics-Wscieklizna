# Generates the dataset WITHOUT a window (Colab / server).
# Usage:  EGL_PLATFORM=surfaceless python generate_dataset.py <number of images> <output folder> [seed]
import sys

import moderngl_window

from phong_window import PhongWindow

n_images = sys.argv[1] if len(sys.argv) > 1 else '3000'
output_dir = sys.argv[2] if len(sys.argv) > 2 else '../output/'
seed = sys.argv[3] if len(sys.argv) > 3 else '0'

if __name__ == '__main__':
    moderngl_window.run_window_config(PhongWindow, args=[
        "--shaders_dir_path=../resources/shaders/phong",
        "--shader_name=phong",
        "--model_name=sphere.obj",
        f"--output_path={output_dir}",
        f"--n_images={n_images}",
        f"--seed={seed}",
        "--window=headless",
        "--backend=egl",
    ])
