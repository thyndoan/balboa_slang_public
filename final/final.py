"""
Final project renderer.

Most of this file follows hw2_6() in hw2/hw2.py.
We import the helper functions from HW2 instead of copying them.

Run: uv run python main.py final scenes/final/cube_scene.json
"""

import numpy as np
import slangpy as spy

# Scene loading from HW2 (parse_scene, TriangleMesh, keyframes).
from hw2 import hw2_scene

# GPU helpers from HW2:
#   upload_mesh, create_render_objects, clear_targets, draw_mesh -> HW2.6
#   clip_projection_matrix                                       -> HW2.6
#   cam_to_world_at, model_matrix_at (keyframe animation)        -> HW2.4
#   run_app, time_from_args (window or save to PNG)              -> HW2
from hw2.hw2 import (upload_mesh, create_render_objects, clear_targets,
                     draw_mesh, clip_projection_matrix, cam_to_world_at,
                     model_matrix_at, run_app, time_from_args)


def final_render(args):
    slang_device = spy.create_device()

    # For now we use the HW2.6 shader (vertex colors, no lighting).
    program = slang_device.load_program(
        "hw2/hw2_6.slang", ["vertex_main", "fragment_main"])

    # Load the scene (same JSON format as HW2).
    scene = hw2_scene.parse_scene(args.scene)
    camera = scene.camera
    width, height = camera.resolution
    a = width / height

    # Upload each mesh to the GPU once (same as HW2.6).
    gpu_meshes = [
        upload_mesh(slang_device, mesh, width, height, {
            'vertices': (mesh.vertices, 'float3'),
            'vertex_colors': (mesh.vertex_colors, 'float3'),
        })
        for mesh in scene.meshes
    ]

    # Color/depth images, pipeline, and render pass (from HW2.6).
    (color_image, depth_image, color_view, depth_view,
     pipeline, render_pass_desc) = create_render_objects(
        slang_device, program, scene, width, height)
    clip_projection = clip_projection_matrix(camera, a)

    def render_frame(command_encoder, t):
        # Camera at time t (keyframes from HW2.4).
        t = t % scene.duration
        cam_to_world = cam_to_world_at(camera, t)
        view_matrix = np.linalg.inv(cam_to_world).astype(np.float32)

        clear_targets(command_encoder, color_image, depth_image,
                      scene.background)
        render_pass = command_encoder.begin_render_pass(render_pass_desc)

        # Draw each mesh: MVP = projection * view * model (HW2.6).
        for mesh, gpu_mesh in zip(scene.meshes, gpu_meshes):
            model_matrix = model_matrix_at(mesh, t).astype(np.float32)
            MVP = clip_projection @ view_matrix @ model_matrix

            draw_mesh(render_pass, pipeline, mesh, gpu_mesh, {
                'MVP': spy.float4x4(MVP.astype(np.float32)),
                'vertices': gpu_mesh['vertices'],
                'vertex_colors': gpu_mesh['vertex_colors'],
            })

        render_pass.end()

    # Open a window, or save one frame with -output (from HW2).
    run_app(args, slang_device, color_image, render_frame,
            time_from_args(args, scene))