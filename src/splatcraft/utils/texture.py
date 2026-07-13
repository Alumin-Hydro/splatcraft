"""Writing a mesh Unity can actually read the colour of.

Stage 4 fuses RGB into the mesh as *vertex colours*, and Open3D will happily write them
into the .obj as three extra floats on each `v` line. Nothing downstream reads them:
**Unity's built-in OBJ importer parses `v`, `vt`, `vn` and `f` and silently discards
vertex colours.** The mesh lands in the editor as an untextured grey blob with no UVs,
and there is no material you can assign that rescues it, because the colour was dropped
before any shader could see it. VRChat's shaders want a texture anyway.

So don't ship vertex colours -- ship the thing Unity does read. Unwrap the mesh with
xatlas, rasterise the vertex colours into an atlas, and write a plain `.obj` + `.mtl` +
`.png`, which Unity imports natively with no extra packages.

This is a fidelity-preserving fix, not an upgrade: the source colour is one sample per
vertex, so the baked texture is exactly as smooth as Gouraud-interpolated vertex colours
were -- no sharper.

**And that is very blurry.** Seen in Unity on 2026-07-13: the colour survives the import,
which is what this module set out to fix, but 18,687 vertex samples spread over a 9-unit
outdoor scene is the detail of a ~137x137 image stretched over the whole thing. Raising
`texture_resolution` does nothing about it -- there is no more colour to find, only more
texels to interpolate the same samples into.

The real fix is to stop using the vertex colours as the source and project the *training
images* onto the mesh instead: for each texel, find the cameras that see its 3D point,
sample the frames, blend by view angle. `utils.nerfstudio.TrainedModel` already renders
every training view with its pose, depth and intrinsics, so all the inputs are in hand.
That is the next job here, not a bigger texture.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# Bilinear filtering samples just outside each UV island. Without padding, those samples
# pull in the empty background and every seam shows up in-world as a dark crack.
DILATE_PASSES = 8


def write_textured_obj(mesh, obj_path: Path, resolution: int = 1024) -> None:
    """Unwrap `mesh`, bake its vertex colours to a texture, and write obj + mtl + png.

    `mesh` is an open3d TriangleMesh. The .mtl and .png are written alongside `obj_path`
    and referenced by relative name, so the three files must travel together.

    Falls back to a plain untextured .obj if the mesh carries no vertex colours.
    """
    import open3d as o3d

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    colours = np.asarray(mesh.vertex_colors)

    if len(colours) != len(vertices):
        log.warning(
            "Mesh has no vertex colours; writing an untextured .obj. "
            "It will import into Unity as grey geometry."
        )
        if not o3d.io.write_triangle_mesh(str(obj_path), mesh):
            raise RuntimeError(f"Failed to write mesh to {obj_path}")
        return

    uv_vertices, uv_faces, uvs = _unwrap(vertices, faces)
    texture = _bake(uvs, uv_faces, colours[uv_vertices], resolution)

    _write_obj(obj_path, vertices[uv_vertices], uvs, uv_faces)
    log.info(
        "Mesh written to %s with a %dx%d baked texture (%d verts after UV splitting)",
        obj_path, resolution, resolution, len(uv_vertices),
    )

    from PIL import Image

    Image.fromarray((texture * 255).round().astype(np.uint8)).save(
        obj_path.with_name("albedo.png")
    )
    obj_path.with_suffix(".mtl").write_text(
        "newmtl albedo\nKa 1 1 1\nKd 1 1 1\nd 1\nillum 1\nmap_Kd albedo.png\n",
        encoding="utf-8",
    )


def _unwrap(vertices: np.ndarray, faces: np.ndarray):
    """UV-unwrap with xatlas. Returns (vertex_map, faces, uvs).

    xatlas splits vertices that straddle a UV seam, so it hands back a *new* vertex list.
    `vertex_map[i]` is the original vertex that new vertex `i` came from -- which is how
    the colours (and positions) follow the split.
    """
    import xatlas

    vertex_map, uv_faces, uvs = xatlas.parametrize(vertices, faces)
    log.info(
        "Unwrapped %d triangles into a UV atlas (%d -> %d verts across seams)",
        len(uv_faces), len(vertices), len(vertex_map),
    )
    return vertex_map, uv_faces.astype(np.int64), uvs


def _bake(
    uvs: np.ndarray, faces: np.ndarray, colours: np.ndarray, resolution: int
) -> np.ndarray:
    """Rasterise per-vertex colours into a [resolution, resolution, 3] float texture."""
    texture = np.zeros((resolution, resolution, 3), dtype=np.float64)
    filled = np.zeros((resolution, resolution), dtype=bool)

    # Image rows run top-down; the .obj `vt` axis runs bottom-up. Rasterise at
    # row = (1 - v) * H so the two agree, and write `vt` out unflipped.
    px = uvs[:, 0] * (resolution - 1)
    py = (1.0 - uvs[:, 1]) * (resolution - 1)

    for face in faces:
        x, y, colour = px[face], py[face], colours[face]

        x0 = max(int(np.floor(x.min())), 0)
        x1 = min(int(np.ceil(x.max())), resolution - 1)
        y0 = max(int(np.floor(y.min())), 0)
        y1 = min(int(np.ceil(y.max())), resolution - 1)
        if x1 < x0 or y1 < y0:
            continue

        area = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(area) < 1e-12:
            continue  # degenerate once projected into UV space

        gx, gy = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float64),
            np.arange(y0, y1 + 1, dtype=np.float64),
        )
        w0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / area
        w1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / area
        w2 = 1.0 - w0 - w1

        # A small tolerance so a pixel centre landing exactly on a shared edge is
        # claimed by one of the two triangles rather than neither.
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue

        blended = w0[..., None] * colour[0] + w1[..., None] * colour[1] \
            + w2[..., None] * colour[2]
        rows = gy[inside].astype(int)
        cols = gx[inside].astype(int)
        texture[rows, cols] = np.clip(blended[inside], 0.0, 1.0)
        filled[rows, cols] = True

    coverage = filled.sum()
    log.info(
        "Baked %d texels (%.0f%% of the atlas); padding the seams",
        coverage, 100 * coverage / resolution**2,
    )
    return _dilate(texture, filled)


def _dilate(texture: np.ndarray, filled: np.ndarray) -> np.ndarray:
    """Grow the baked texels outwards over the empty background."""
    for _ in range(DILATE_PASSES):
        empty = ~filled
        if not empty.any():
            break

        total = np.zeros_like(texture)
        count = np.zeros(filled.shape, dtype=np.int32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            total += np.roll(np.roll(texture, dy, 0), dx, 1) \
                * np.roll(np.roll(filled, dy, 0), dx, 1)[..., None]
            count += np.roll(np.roll(filled, dy, 0), dx, 1)

        grow = empty & (count > 0)
        texture[grow] = total[grow] / count[grow][..., None]
        filled |= grow

    return texture


def _write_obj(
    obj_path: Path, vertices: np.ndarray, uvs: np.ndarray, faces: np.ndarray
) -> None:
    lines = [f"mtllib {obj_path.with_suffix('.mtl').name}", "usemtl albedo"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices]
    lines += [f"vt {u:.6f} {v:.6f}" for u, v in uvs]
    lines += [
        f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in (faces + 1)
    ]
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
