"""Stage 4: Extract — reconstruct a surface mesh from the trained Gaussians.

We do this by rendering, not by reading the Gaussians' positions.

The obvious approach -- treat the Gaussian centres as a point cloud and run Poisson
reconstruction on it -- does not work, and it fails quietly enough to be worth spelling
out. A surface in 3DGS is not sampled by the centres; it is *covered by the extent* of
flat Gaussians whose centres sit scattered on either side of it, and the representation is
deliberately volumetric and semi-transparent so it can model view-dependent appearance.
Poisson wants a clean, oriented sample of a closed manifold and gets none of those three
things. On a real outdoor scene it returns a crumpled blob, and no setting of the opacity
or density knobs rescues it -- that was measured, not assumed.

So use the model as what it is: a renderer. Render depth from each training camera, fuse
the depth maps into a TSDF volume, and march cubes over it. Points land on the visible
surface by construction, occlusion resolves itself, and the RGB comes along for free as
vertex colour -- which the old path threw away entirely.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from splatcraft.config import SplatCraftConfig
from splatcraft.utils.nerfstudio import TrainedModel, find_train_config
from splatcraft.utils.texture import write_textured_obj

log = logging.getLogger(__name__)

# Views sampled to size the voxel grid before the real pass. Enough for a stable
# percentile, cheap enough not to matter.
SCALE_PROBE_VIEWS = 8

# TSDF fusion leaves speckle where only one or two views saw something. Drop connected
# components smaller than this fraction of the biggest one.
MIN_COMPONENT_FRACTION = 0.02


def extract_mesh(cfg: SplatCraftConfig) -> Path | None:
    """Extract a surface mesh from the trained model.

    Returns the path to mesh.obj, or None if there was nothing to reconstruct.
    """
    cfg.ensure_dirs()
    import open3d as o3d

    # Drop any mesh from a previous run before anything here can fail. Every exit below
    # other than a successful write means "this run produced no mesh" -- including the
    # exceptions, which the pipeline catches and degrades past -- and a missing file is the
    # only way the stages after us can tell that apart from "a previous run produced one".
    # The material and texture travel with the .obj, so they go too: a stale albedo.png
    # left next to a fresh mesh would texture it with the last run's colours.
    mesh_path = cfg.mesh_dir / "mesh.obj"
    for stale in (mesh_path, mesh_path.with_suffix(".mtl"), cfg.mesh_dir / "albedo.png"):
        stale.unlink(missing_ok=True)

    config_yml = find_train_config(cfg.nerfstudio_dir)
    if config_yml is None:
        raise FileNotFoundError(
            f"No trained model under {cfg.nerfstudio_dir}. Stage 4 renders the model, so "
            f"it needs the checkpoint, not just the exported .ply."
        )

    model = TrainedModel(config_yml, cfg.tsdf_min_accumulation)

    # Pass 1: how big is this scene? The world is in nerfstudio's normalised units, so the
    # voxel size has to be derived from what the cameras actually see, not hardcoded.
    log.info("Probing scene scale")
    depths = [
        view.depth[view.depth > 0]
        for view in model.views(stride=max(1, len(model) // SCALE_PROBE_VIEWS))
    ]
    depths = [d[:: max(1, d.size // 20_000)] for d in depths if d.size]

    if not depths:
        log.warning("Nothing rendered above the accumulation threshold. Skipping mesh.")
        return None

    # p95 rather than the max: the tail is the far field across the road, which is seen by
    # few views, reconstructed badly, and not what anyone is shipping to VRChat.
    scene_depth = float(np.percentile(np.concatenate(depths), 95))
    voxel = scene_depth / cfg.tsdf_resolution
    depth_trunc = scene_depth
    log.info(
        "Scene depth (p95) %.3f -> voxel %.5f, truncation %.3f",
        scene_depth, voxel, depth_trunc,
    )

    # Pass 2: fuse.
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel,
        sdf_trunc=voxel * 5,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    fused = 0
    for view in model.views():
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(view.rgb)),
            o3d.geometry.Image(np.ascontiguousarray(view.depth)),
            depth_scale=1.0,
            depth_trunc=depth_trunc,
            convert_rgb_to_intensity=False,
        )
        k = view.intrinsics
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            view.width, view.height, k[0, 0], k[1, 1], k[0, 2], k[1, 2],
        )
        volume.integrate(rgbd, intrinsic, view.w2c)
        fused += 1
        if fused % 25 == 0:
            log.info("Fused %d views", fused)

    log.info("Fused %d views; extracting surface", fused)
    mesh = volume.extract_triangle_mesh()

    if len(mesh.triangles) == 0:
        log.warning("TSDF fusion produced no geometry. Skipping mesh.")
        return None

    # Speckle: voxels only one view ever saw. Keep the components that carry the scene.
    before = len(mesh.triangles)
    labels, counts, _ = mesh.cluster_connected_triangles()
    labels = np.asarray(labels)
    counts = np.asarray(counts)
    if counts.size:
        keep = counts >= counts.max() * MIN_COMPONENT_FRACTION
        mesh.remove_triangles_by_mask(~keep[labels])
        mesh.remove_unreferenced_vertices()
        log.info(
            "Dropped %d speckle components: %d -> %d triangles",
            int((~keep).sum()), before, len(mesh.triangles),
        )

    if len(mesh.triangles) == 0:
        log.warning("Nothing left after removing speckle. Skipping mesh.")
        return None

    if len(mesh.triangles) > cfg.target_face_count:
        log.info(
            "Decimating %d -> %d triangles",
            len(mesh.triangles), cfg.target_face_count,
        )
        mesh = mesh.simplify_quadric_decimation(cfg.target_face_count)

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    # Not write_triangle_mesh(write_vertex_colors=True): Unity's OBJ importer discards
    # vertex colours, so the RGB this stage worked to keep would be thrown away at the
    # last step. Bake it into a texture instead -- see utils.texture.
    write_textured_obj(mesh, mesh_path, cfg.texture_resolution)
    return mesh_path
