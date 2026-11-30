"""
Final project renderer.

Most of this file follows hw2_7() in hw2/hw2.py.
We import the helper functions from HW2 instead of copying them.

New in the final project: each object in the scene JSON can have
    "subdivision": number of Loop levels (default 0)
    "wave": {"amplitude": a, "speed": w}   (optional, for bending the cage)
    "color": [r, g, b]                     (optional, one color for the mesh)
    "emissive": strength                   (optional, the object glows)
    "rim": strength                        (optional, default 1, 0 = no rim light)
    "fly": {"radius", "height", "speed", "phase", "blink"}  (optional, firefly)
    "group": name                          (optional, move with a group)
and the scene can have
    "ambient": [r, g, b], "rim": [r, g, b]  (night lighting)
    "stars": {"count", "radius", "size", "seed"}  (stars made in code)
    "grass": {"count", "radius", "height", "seed"}  (grass made in code)
    "bushes": {"count", "radius", "seed"}  (lumpy cages, Loop subdivided)
    "keep_clear": [[x, z, r], ...]  (no grass or bushes in these circles)
    "groups": {name: {"parent": name, "transform_keyframes": [...]}}
        Parts in a group move together (like a parent in a scene graph).
        Example: all cat parts are in "cat" (the jump), and the head parts
        are in "head" (looking around), whose parent is "cat".

Run: uv run python main.py final scenes/final/levels.json
Cages only: add -subdivision 0 (forces every object to this level)
Video: uv run python main.py final scenes/final/night_scene.json -video videos/final.mp4
"""

import json
import math
from pathlib import Path

import imageio.v2 as imageio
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
                     model_matrix_at, run_app, time_from_args,
                     interpolate_transformation)

# Our subdivision code (commit 1).
from final.subdivision import compute_vertex_normals
from final.subdivision_matrix import subdivision_operator, loop_subdivide_matrix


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


def make_stars(count, radius, size, seed):
    """
    Many tiny glowing octahedra on a big dome, in ONE mesh.
    One mesh = one draw call, so 300 stars are as cheap as one object.
    """
    rng = np.random.default_rng(seed)
    octa_v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0],
                       [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    octa_f = np.array([[0, 2, 4], [4, 2, 1], [1, 2, 5], [5, 2, 0],
                       [4, 3, 0], [1, 3, 4], [5, 3, 1], [0, 3, 5]])
    tints = np.array([[1.0, 1.0, 1.0], [0.8, 0.9, 1.0], [1.0, 0.95, 0.8]])

    vertices, faces, colors = [], [], []
    for i in range(count):
        # Random direction in the upper half of the sky.
        d = rng.normal(size=3)
        d[1] = abs(d[1]) + 0.05
        d /= np.linalg.norm(d)
        s = size * rng.uniform(0.5, 1.0)
        brightness = rng.uniform(0.4, 1.0)
        vertices.append(radius * d + s * octa_v)
        faces.append(octa_f + 6 * i)
        colors.append(np.tile(tints[i % 3] * brightness, (6, 1)))

    return simple_mesh(vertices, faces, colors, emissive=1.0, rim=0.0)


def simple_mesh(vertices, faces, colors, emissive=0.0, rim=0.0,
                Ks=0.0, exponent=1.0):
    """One mesh made in code (stars, grass, bushes) from lists of pieces."""
    mesh = hw2_scene.TriangleMesh(
        vertices=np.concatenate(vertices).astype(np.float32),
        faces=np.concatenate(faces).astype(np.int32),
        vertex_colors=np.concatenate(colors).astype(np.float32),
        vertex_normals=None, vertex_uvs=None,
        model_matrix=np.eye(4, dtype=np.float32), transform_keyframes=[],
        material={'Ks': [Ks, Ks, Ks], 'exponent': exponent})
    subdivide(mesh, 0)   # also computes the normals
    mesh.wave, mesh.fly, mesh.emissive, mesh.rim = None, None, emissive, rim
    mesh.group = None
    return mesh


def random_spots(rng, count, radius, keep_clear, near=None):
    """
    Random (x, z) points in a disk, but not inside the keep_clear circles.
    With `near`: same density inside `near`, fewer points farther away.
    """
    spots = []
    while len(spots) < count:
        x, z = rng.uniform(-radius, radius, size=2)
        d2 = x * x + z * z
        if d2 > radius * radius:
            continue
        if near is not None and d2 > near * near and rng.uniform() > near * near / d2:
            continue
        if any((x - cx) ** 2 + (z - cz) ** 2 < r * r for cx, cz, r in keep_clear):
            continue
        spots.append((x, z))
    return spots


def make_grass(count, radius, height, seed, keep_clear, near=6.0):
    """
    Many thin grass blades (one triangle each) in ONE mesh.
    Dark at the bottom, lighter at the tip.
    Far away (beyond `near`) the blades are fewer but bigger, because we
    cannot see single blades there anyway. So the field reaches the horizon.
    """
    rng = np.random.default_rng(seed)
    dark, light = np.array([0.02, 0.05, 0.03]), np.array([0.12, 0.24, 0.12])
    vertices, faces, colors = [], [], []
    for i, (x, z) in enumerate(random_spots(rng, count, radius, keep_clear,
                                            near=near)):
        grow = max(1.0, np.hypot(x, z) / near)      # bigger blades far away
        h = height * rng.uniform(0.5, 1.2) * grow
        w = 0.015 * rng.uniform(0.7, 1.3) * grow
        a = rng.uniform(0, np.pi)                     # blade direction
        side = np.array([np.cos(a), 0, np.sin(a)]) * w
        lean = rng.normal(scale=0.25 * h, size=3)     # tip leans a little
        lean[1] = 0
        base = np.array([x, 0.0, z])
        vertices.append([base - side, base + side, base + lean + [0, h, 0]])
        faces.append([[3 * i, 3 * i + 1, 3 * i + 2]])
        colors.append([dark, dark, light * rng.uniform(0.7, 1.2)])
    return simple_mesh(np.array(vertices), np.array(faces), np.array(colors),
                       rim=0.3)


def make_bushes(count, radius, seed, keep_clear, cage_file):
    """
    Each bush: 12-20 small lumpy ball cages (random bumps), piled into a dome,
    then 2 Loop steps each. Every bush gets a different, leafy shape.
    All bushes are ONE mesh.
    """
    with open(cage_file, 'r') as f:
        cage = json.load(f)
    ball_v = np.array(cage['vertices'], dtype=np.float64)
    ball_v /= np.linalg.norm(ball_v, axis=1, keepdims=True)
    ball_f = np.array(cage['faces'])

    rng = np.random.default_rng(seed)
    vertices, faces, colors, offset = [], [], [], 0
    for x, z in random_spots(rng, count, radius, keep_clear):
        R = rng.uniform(0.35, 0.7)                    # size of the whole bush
        for k in range(rng.integers(12, 21)):
            # Put each small ball on a dome shape (k = 0 is the middle one).
            theta = rng.uniform(0, 2 * np.pi)
            phi = 0.0 if k == 0 else rng.uniform(0.3, 1.4)
            r = R * rng.uniform(0.22, 0.38)
            center = np.array([x + R * np.sin(phi) * np.cos(theta),
                               max(r * 0.7, 0.9 * R * np.cos(phi)),
                               z + R * np.sin(phi) * np.sin(theta)])

            # Random bumps on the cage, then make it smooth with subdivision.
            bumpy = ball_v * rng.uniform(0.6, 1.4, size=(len(ball_v), 1))
            v, f = loop_subdivide_matrix(bumpy, ball_f, 2)
            v = v * r + center

            # Each small ball gets its own green, darker near the ground.
            leaf = np.array([0.04, 0.12, 0.05]) * rng.uniform(0.6, 1.4)
            t = np.clip(v[:, 1] / (1.2 * R), 0, 1)[:, None]
            vertices.append(v)
            faces.append(f + offset)
            colors.append(leaf * (0.4 + 0.6 * t))
            offset += len(v)
    return simple_mesh(vertices, faces, colors, rim=0.12, Ks=0.02, exponent=8.0)


def fly_offset(fly, t):
    """Firefly path: a slow, wobbly loop around its start position."""
    a = fly['speed'] * t + fly['phase']
    offset = np.eye(4, dtype=np.float32)
    offset[:3, 3] = [fly['radius'] * np.cos(a),
                     fly['height'] * np.sin(1.7 * a),
                     fly['radius'] * np.sin(1.3 * a)]
    return offset


def blink(fly, t):
    """Firefly light goes slowly bright and dark."""
    b = 0.5 + 0.5 * np.sin(fly['blink'] * t + fly['phase'])
    return 0.35 + 0.65 * b * b


def group_matrix(groups, name, t):
    """
    World matrix of a group at time t: parent matrix @ own keyframes.
    Keyframes use interpolate_transformation from HW2.4.
    """
    if name is None:
        return np.eye(4, dtype=np.float32)
    group = groups[name]
    own = hw2_scene.compose_transformations(
        interpolate_transformation(group['transform_keyframes'], t))
    parent = group_matrix(groups, group.get('parent'), t)
    return (parent @ own).astype(np.float32)


def record_video(slang_device, color_image, render_frame, duration, output, fps):
    """
    Render every frame at an exact time and save an mp4.
    Based on record_hw4() in hw4/record.py. HW4 had to step a simulation,
    but our scene only depends on time, so frame i is just t = i / fps.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_count = math.ceil(duration * fps)

    writer = imageio.get_writer(
        str(output), fps=fps, codec='libx264',
        pixelformat='yuv420p', macro_block_size=1)
    with writer:
        for frame in range(frame_count):
            command_encoder = slang_device.create_command_encoder()
            render_frame(command_encoder, frame / fps)
            submission = slang_device.submit_command_buffer(
                command_encoder.finish())
            slang_device.wait_for_submit(submission)

            # Linear color -> sRGB -> 8-bit (same as HW4).
            rgb = np.clip(color_image.to_numpy()[:, :, :3], 0.0, 1.0)
            rgb = np.where(rgb <= 0.0031308, 12.92 * rgb,
                           1.055 * np.power(rgb, 1.0 / 2.4) - 0.055)
            writer.append_data(np.ascontiguousarray(
                (rgb * 255.0 + 0.5).astype(np.uint8)))
    print(f'Saved {output} ({frame_count} frames)')


def load_scene(filename, force_level=None):
    """
    Load the scene with HW2's parse_scene, then subdivide each object.
    force_level: use this level for every object (for comparison pictures).
    """
    scene = hw2_scene.parse_scene(filename)

    # parse_scene ignores our new fields, so we read the JSON again for them.
    with open(filename, 'r') as f:
        data = json.load(f)
    objects = data['objects']

    for mesh, obj in zip(scene.meshes, objects):
        # One color for the whole mesh (like Kd in HW3).
        if 'color' in obj:
            mesh.vertex_colors = np.tile(
                np.array(obj['color'], dtype=np.float32),
                (len(mesh.vertices), 1))
        level = obj.get('subdivision', 0) if force_level is None else force_level
        subdivide(mesh, level)
        mesh.wave = obj.get('wave')   # None if the cage does not move
        mesh.fly = obj.get('fly')     # None if it is not a firefly
        mesh.emissive = obj.get('emissive', 0.0)
        mesh.rim = obj.get('rim', 1.0)
        mesh.group = obj.get('group')   # None if it moves alone

    # Night lighting (default: the same 0.2 ambient as HW2.7, no rim).
    scene.ambient = data.get('ambient', [0.2, 0.2, 0.2])
    scene.rim = data.get('rim', [0.0, 0.0, 0.0])
    scene.groups = data.get('groups', {})
    if 'stars' in data:
        scene.meshes.append(make_stars(**data['stars']))
    keep_clear = data.get('keep_clear', [])
    if 'grass' in data:
        scene.meshes.append(make_grass(**data['grass'], keep_clear=keep_clear))
    if 'bushes' in data:
        cage_file = str(Path(filename).parent / 'ball.json')
        scene.meshes.append(make_bushes(**data['bushes'], keep_clear=keep_clear,
                                        cage_file=cage_file))
    return scene


def final_render(args):
    slang_device = spy.create_device()

    # Our shader: vertex colors + Blinn-Phong lighting (based on HW2.7).
    program = slang_device.load_program(
        "final/final_shade.slang", ["vertex_main", "fragment_main"])

    # Load the scene (HW2 format) and subdivide the objects.
    scene = load_scene(args.scene, getattr(args, 'subdivision', None))    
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
            # Move the part with its group (the whole cat, the head, ...).
            model_matrix = group_matrix(scene.groups, mesh.group, t) @ model_matrix
            emissive = mesh.emissive
            if mesh.fly is not None:
                # Move the firefly along its path, and make it blink.
                model_matrix = fly_offset(mesh.fly, t) @ model_matrix
                emissive = emissive * blink(mesh.fly, t)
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
                # Night lighting and glow (new in the final project).
                'ambient': spy.float3(scene.ambient),
                'rim': spy.float3(np.array(scene.rim) * mesh.rim),
                'emissive': float(emissive),
            })

        render_pass.end()

    # Save the whole animation as a video (-video).
    if getattr(args, 'video', None):
        record_video(slang_device, color_image, render_frame,
                     scene.duration, args.video, args.fps)
        return

    # Open a window, or save one frame with -output (from HW2).
    run_app(args, slang_device, color_image, render_frame,
            time_from_args(args, scene))