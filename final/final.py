"""
Final project renderer.

Most of this file follows hw2_7() in hw2/hw2.py.
We import the helper functions from HW2 instead of copying them.

New in the final project: each object in the scene JSON can have
    "subdivision": number of Loop levels (default 0)
    "wave": {"amplitude": a, "speed": w}   (optional, for bending the cage)
    "color": [r, g, b]                     (optional, one color for the mesh)

Run: uv run python main.py final scenes/final/levels.json
"""

import json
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

# Our subdivision code (commit 1).
from final.subdivision import compute_vertex_normals
from final.subdivision_matrix import subdivision_operator


def subdivide(mesh, levels):
    """
    Subdivide positions and colors `levels` times, then compute normals.
    We keep the cage and S_total, so we can move the cage later.
    """
    cage = np.asarray(mesh.vertices, dtype=np.float64)
    colors = np.asarray(mesh.vertex_colors, dtype=np.float64)

    # One matrix for all levels. The same S works for positions and colors.
    S_total, faces = subdivision_operator(mesh.faces, len(cage), levels)
    vertices = S_total @ cage

    mesh.cage = cage
    mesh.S_total = S_total
    mesh.vertices = vertices.astype(np.float32)
    mesh.vertex_colors = (S_total @ colors).astype(np.float32)
    mesh.faces = faces
    # The shape changed, so we need new normals (from subdivision.py).
    mesh.vertex_normals = compute_vertex_normals(vertices, faces)
    return mesh


def wave_cage(cage, t, amplitude, speed):
    """
    Bend the cage like a tail: a side-to-side wave along x.
    The base (smallest x) does not move. The tip moves the most.
    """
    x = cage[:, 0]
    u = (x - x.min()) / (x.max() - x.min())   # 0 at the base, 1 at the tip
    moved = cage.copy()
    moved[:, 2] += amplitude * u * u * np.sin(speed * t - 2.0 * u)
    return moved


def load_scene(filename):
    """Load the scene with HW2's parse_scene, then subdivide each object."""
    scene = hw2_scene.parse_scene(filename)

    # parse_scene ignores "subdivision", so we read the JSON again for it.
    with open(filename, 'r') as f:
        objects = json.load(f)['objects']

    for mesh, obj in zip(scene.meshes, objects):
        # One color for the whole mesh (like Kd in HW3).
        if 'color' in obj:
            mesh.vertex_colors = np.tile(
                np.array(obj['color'], dtype=np.float32),
                (len(mesh.vertices), 1))
        subdivide(mesh, obj.get('subdivision', 0))
        mesh.wave = obj.get('wave')   # None if the cage does not move
    return scene


def final_render(args):
    slang_device = spy.create_device()

    # Our shader: vertex colors + Blinn-Phong lighting (based on HW2.7).
    program = slang_device.load_program(
        "final/final_shade.slang", ["vertex_main", "fragment_main"])

    # Load the scene (HW2 format) and subdivide the objects.
    scene = load_scene(args.scene)
    camera = scene.camera
    width, height = camera.resolution
    a = width / height

    # Upload each mesh to the GPU once (same as HW2.7).
    gpu_meshes = [
        upload_mesh(slang_device, mesh, width, height, {
            'vertices': (mesh.vertices, 'float3'),
            'vertex_normals': (mesh.vertex_normals, 'float3'),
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

        # Animated cages: move the cage, then reuse the same S_total.
        for mesh, gpu_mesh in zip(scene.meshes, gpu_meshes):
            if mesh.wave is not None:
                cage = wave_cage(mesh.cage, t, mesh.wave['amplitude'],
                                 mesh.wave['speed'])
                vertices = mesh.S_total @ cage
                normals = compute_vertex_normals(vertices, mesh.faces)
                # Wait until the GPU is done with the last frame,
                # then copy the new positions and normals to the GPU.
                slang_device.wait_for_idle()
                gpu_mesh['vertices'].copy_from_numpy(
                    vertices.astype(np.float32))
                gpu_mesh['vertex_normals'].copy_from_numpy(normals)

        clear_targets(command_encoder, color_image, depth_image,
                      scene.background)
        render_pass = command_encoder.begin_render_pass(render_pass_desc)

        # Draw each mesh: MVP = projection * view * model (HW2.7).
        for mesh, gpu_mesh in zip(scene.meshes, gpu_meshes):
            model_matrix = model_matrix_at(mesh, t).astype(np.float32)
            # Normals use the inverse transpose of the model matrix (HW2.7).
            normal_matrix = np.linalg.inv(model_matrix[:3, :3]).T
            MVP = clip_projection @ view_matrix @ model_matrix

            draw_mesh(render_pass, pipeline, mesh, gpu_mesh, {
                'MVP': spy.float4x4(MVP.astype(np.float32)),
                'model_matrix': spy.float4x4(model_matrix),
                'normal_matrix': spy.float3x3(normal_matrix.astype(np.float32)),
                'vertices': gpu_mesh['vertices'],
                'vertex_normals': gpu_mesh['vertex_normals'],
                'vertex_colors': gpu_mesh['vertex_colors'],
                # Light and material (same as HW2.7).
                'light_dir': spy.float3(scene.light_dir),
                'light_color': spy.float3(scene.light_color),
                'camera_position': spy.float3(cam_to_world[:3, 3]),
                'Ks': spy.float3(mesh.material['Ks']),
                'exponent': mesh.material['exponent'],
            })

        render_pass.end()

    # Open a window, or save one frame with -output (from HW2).
    run_app(args, slang_device, color_image, render_frame,
            time_from_args(args, scene))