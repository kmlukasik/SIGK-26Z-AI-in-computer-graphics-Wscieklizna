import csv
import os.path

import moderngl
import numpy as np
from PIL import Image
from pyrr import Matrix44

import scene
from base_window import BaseWindow

CSV_COLUMNS = ['image', 'sphere_x', 'sphere_y', 'sphere_z', 'diffuse_r', 'diffuse_g', 'diffuse_b',
               'shininess', 'light_x', 'light_y', 'light_z']


class PhongWindow(BaseWindow):

    @classmethod
    def add_arguments(cls, parser):
        super().add_arguments(parser)
        parser.add_argument('--n_images', type=int, default=3000, help='How many images to render')
        parser.add_argument('--seed', type=int, default=0, help='Seed of the random generator')

    def __init__(self, **kwargs):
        super(PhongWindow, self).__init__(**kwargs)
        self.frame = 0
        self.rng = np.random.default_rng(self.argv.seed)
        self.params_file = None
        if self.output_path:
            self.params_file = open(os.path.join(self.output_path, 'params.csv'), 'w', newline='')
            self.params_writer = csv.writer(self.params_file)
            self.params_writer.writerow(CSV_COLUMNS)

    def init_shaders_variables(self):
        self.model_view_projection = self.program["model_view_projection"]
        self.model_matrix = self.program["model_matrix"]
        self.material_diffuse = self.program["material_diffuse"]
        self.material_shininess = self.program["material_shininess"]
        self.light_position = self.program["light_position"]
        self.camera_position = self.program["camera_position"]

    def on_render(self, time: float, frame_time: float):
        if self.frame >= self.argv.n_images:                  # all images are ready - the window can be closed
            if self.params_file:
                self.params_file.close()
            self.wnd.close()
            return

        self.ctx.clear(0.0, 0.0, 0.0, 0.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

        # random parameters of the scene (see scene.py)
        params = scene.sample_scene(self.rng)
        model_translation = params['position']
        material_diffuse = params['diffuse'] / 255.0          # the shader wants values from 0 to 1
        material_shininess = params['shininess']
        light_position = params['light']

        camera_position = scene.CAMERA_POSITION
        model_matrix = Matrix44.from_translation(model_translation)
        proj = Matrix44.perspective_projection(scene.FOV_DEGREES, self.aspect_ratio, 0.1, 1000.0)
        lookat = Matrix44.look_at(
            camera_position,
            scene.CAMERA_TARGET,
            scene.CAMERA_UP,
        )

        model_view_projection = proj * lookat * model_matrix

        self.model_view_projection.write(model_view_projection.astype('f4').tobytes())
        self.model_matrix.write(model_matrix.astype('f4').tobytes())
        self.material_diffuse.write(np.array(material_diffuse, dtype='f4').tobytes())
        self.material_shininess.write(np.array([material_shininess], dtype='f4').tobytes())
        self.light_position.write(np.array(light_position, dtype='f4').tobytes())
        self.camera_position.write(np.array(camera_position, dtype='f4').tobytes())

        self.vao.render()
        if self.output_path:
            img = (
                Image.frombuffer('RGBA', self.wnd.size, self.wnd.fbo.read(components=4))
                     .transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            )
            file_name = f'image_{self.frame:04}.png'
            img.save(os.path.join(self.output_path, file_name))
            self.params_writer.writerow([file_name, *model_translation, *params['diffuse'],
                                         params['shininess'], *light_position])
            self.frame += 1
