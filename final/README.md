# Final project: Loop subdivision

We decided to add Loop subdivision to our HW2. Each step splits every triangle into 4 and smooths the mesh.

- To see all the images: [images](report_images)
- To see the final video: [cat_scene](../videos/final.mp4)

## Subdivision

- `final/subdivision.py`: This is our first implementation using Python loops. It updates existing vertices with Loop's smoothing weights and creates new vertices along edges. It can also splits each triangle into four, updates vertex colors, UVs/normals. It is easier to read and understand but slower than the matrix version.
- `final/subdivision_matrix.py`: this one is a faster version using a sparse matrix. We made the new vertices by saving all the weights of all the new vertices in one table (called matrix `S`), then we get new vertices with this formula: `new_vertices = S @ old_vertices`. Also, most numbers in `S` are 0, so we only save the numbers that are not 0.
- `final/test_subdivision.py`: this is the test file, including tests to check that the fast version gives the same answer as the slow version. It also tests to make sure after subdivision, all flat meshes still stay on the same plane.
- Run the test: `uv run python -m final.test_subdivision`. You should see: All 6 tests passed.

## Rendering

- `final/final.py` draws our scenes. It reuses our HW2 rendering code. Also, it uses `final/final_shade.slang`: vertex colors with Blinn-Phong lighting (based on our HW2.7 shader).

- Run: `uv run python main.py final scenes/final/cube_scene.json`

- Each object in the scene file can have `"subdivision": <level>`. We use the same matrix `S` for positions and colors.

- Run: `uv run python main.py final scenes/final/levels.json` (the same cube at level 0, 1, 2, 3). We can see the 4 different cubes with 4 different subdivision levels.

## Animation

- `"wave"` in the scene file bends the cage every frame (like a tail).
- We build one matrix `S_total` for all levels only once. Each frame is just `S_total @ cage`, because the faces do not change.
- Run: `uv run python main.py final scenes/final/tail_scene.json` (top: cage, bottom: smooth waving tail)

- `"groups"`: parts in a group move together. All cat parts are in `"cat"` (turn, crouch, jump, land). The head parts are in `"head"` (parent `"cat"`), so the head can follow a firefly while the body moves.
- The legs have their own groups (`"front_legs"`, `"hind_legs"`, parent `"cat"`). They rotate around the shoulder and the hip, so the front paws reach forward and the back legs push back during the jump.
- Keyframes use our HW2.4 `interpolate_transformation`. The head angles are computed so the cat looks at the firefly.
- One firefly has keyframes: it waits in front of the cat, then escapes up when the cat jumps.
- Run: `uv run python main.py final scenes/final/night_scene.json`

## Cat

- Our tuxedo cat from HW3, now sitting. Each part is a cube cage (or a pyramid for the ears) with 2-3 subdivision levels, so the boxes become soft round shapes.
- `"color"` in the scene file gives one color to a whole part (like `Kd` in HW3).
- The tail reuses `tail.json` with `"wave"`, so it swings every frame (all have same `S_total`, but only the cage moves).
- Run: `uv run python main.py final scenes/final/cat_scene.json`. You should see a tuxedo cat sitting.

## Night scene

- Ground (flat square), lake (flattened cube, subdivided into an oval), moon (subdivided icosahedron).
- `"emissive"`: the object glows (moon, stars, fireflies).
- `"stars"`: 500 small stars made in code, all in one mesh.
- `"fly"`: fireflies move in a slow loop and blink.
- - `"grass"`: 25,000 grass blades made in code, all in one mesh.
- `"bushes"`: each bush is 12-20 small ball cages with random bumps, piled into a dome and Loop-subdivided.
- `"keep_clear"`: circles with no grass or bushes (the lake, the cat's path, in front of the camera).
- Night light: blue `"ambient"` light and a `"rim"` light that outlines the cat.
- Run: `uv run python main.py final scenes/final/night_scene.json`

## Experiments

- `uv run python -m final.experiments` measures one subdivision step (loops vs matrix vs reusing S) and checks accuracy. It saves `final/report_images/speed.png` and `final/report_images/results.txt`.
- `-subdivision 0` renders every object as its cage (for before/after pictures).

## Video

- `-video <file.mp4>` renders every frame at an exact time and saves an mp4 (based on our HW4 `record.py`).
- Run: `uv run python main.py final scenes/final/night_scene.json -video videos/final.mp4`

## AI usage

- We used AI to explain what we need to do exactly along with the list and steps we could follow to complete this project. (All the concepts details like loop based and sparse matrix version. All the formula, how it works, etc.)
- We also used AI to help us debugging since we ran into multiple problems.
- We also asked AI to write us the test file to check making sure the subdivision is correct.
- We also asked it to write our scenes ( We described what we wanted, and it helps us build the scene). We modified some of the variables that we wanted to change like color, size, etc.
