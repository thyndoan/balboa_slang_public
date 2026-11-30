"""
Experiments for the report (no GPU needed).

Run from the repository root:
    uv run python -m final.experiments

It saves:
    final/report_images/speed.png    time of one subdivision step: loops vs matrix
    final/report_images/results.txt  the numbers in the plot + the accuracy checks
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # save to a file, no window
import matplotlib.pyplot as plt
import numpy as np

from final.subdivision import loop_subdivide
from final.subdivision_matrix import (subdivision_matrix, loop_subdivide_matrix,
                                      subdivision_operator)
from final.test_subdivision import bumpy_sphere, grid, MESHES

FIGURES = Path("final/report_images")


def best_time(fn, repeat=3):
    """Run fn a few times and keep the fastest time (less noise)."""
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


# 1. SPEED: LOOPS VS MATRIX

def speed_experiment():
    """
    Time one subdivision step on meshes of different sizes.
      - loops:          our first version (subdivision.py)
      - matrix:         build S, then S @ vertices
      - reuse S:        only S_total @ cage (what we do every animation frame)
    """
    rows = []
    for level in range(6):
        v, f = bumpy_sphere(level)
        S, _ = subdivision_matrix(f, len(v))
        loops = best_time(lambda: loop_subdivide(v, f, 1), repeat=1 if level >= 4 else 3)
        matrix = best_time(lambda: loop_subdivide_matrix(v, f, 1))
        reuse = best_time(lambda: S @ v, repeat=20)
        rows.append((len(f), loops, matrix, reuse))
        print(f"  {len(f):6d} faces: loops {loops * 1000:9.2f} ms, "
              f"matrix {matrix * 1000:7.2f} ms, reuse S {reuse * 1000:6.3f} ms")
    return rows


def plot_speed(rows):
    faces = [r[0] for r in rows]
    plt.figure(figsize=(6, 4))
    plt.loglog(faces, [r[1] * 1000 for r in rows], "o-", label="loops (subdivision.py)")
    plt.loglog(faces, [r[2] * 1000 for r in rows], "s-", label="matrix: build S + multiply")
    plt.loglog(faces, [r[3] * 1000 for r in rows], "^-", label="matrix: reuse S (animation)")
    plt.xlabel("number of faces (input mesh)")
    plt.ylabel("time for one step (ms)")
    plt.title("One Loop subdivision step")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "speed.png", dpi=150)
    plt.close()


# 2. ACCURACY CHECKS

def accuracy_checks():
    """The same checks as the tests, but we save the actual numbers."""
    lines = []

    # Fast version vs slow version (largest difference over all test meshes).
    worst = 0.0
    for v, f in MESHES.values():
        for level in range(3):
            a, _ = loop_subdivide(v, f, level)
            b, _ = loop_subdivide_matrix(v, f, level)
            worst = max(worst, np.abs(a - b).max())
    lines.append(f"matrix vs loops, max difference (levels 0-2): {worst:.2e}")

    # Known answer: a flat mesh must stay on its plane.
    a, b, c = 0.3, -0.2, 1.0
    v, f = grid(5, (a, b, c))
    v3, _ = loop_subdivide_matrix(v, f, 3)
    error = np.abs(v3[:, 2] - (a * v3[:, 0] + b * v3[:, 1] + c)).max()
    lines.append(f"flat mesh after 3 levels, max distance to plane: {error:.2e}")

    # Joined matrix (used for animation) vs subdividing step by step.
    v, f = bumpy_sphere(1)
    S_total, _ = subdivision_operator(f, len(v), 3)
    moved = v + 0.1 * np.sin(3 * v)               # move the cage
    step, _ = loop_subdivide_matrix(moved, f, 3)
    lines.append(f"S_total @ moved cage vs step by step (3 levels): "
                 f"{np.abs(S_total @ moved - step).max():.2e}")

    # Each row of S sums to 1.
    S, _ = subdivision_matrix(f, len(v))
    lines.append(f"rows of S, max |sum - 1|: "
                 f"{np.abs(np.asarray(S.sum(axis=1)).ravel() - 1).max():.2e}")
    return lines


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("Speed:")
    rows = speed_experiment()
    plot_speed(rows)

    print("Accuracy:")
    checks = accuracy_checks()
    for line in checks:
        print("  " + line)

    with open(FIGURES / "results.txt", "w") as out:
        out.write("faces, loops_ms, matrix_ms, reuse_S_ms\n")
        for n, loops, matrix, reuse in rows:
            out.write(f"{n}, {loops * 1000:.3f}, {matrix * 1000:.3f}, {reuse * 1000:.4f}\n")
        out.write("\n" + "\n".join(checks) + "\n")
    print(f"Saved {FIGURES / 'speed.png'} and {FIGURES / 'results.txt'}")