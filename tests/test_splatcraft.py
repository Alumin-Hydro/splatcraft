"""Basic tests for SplatCraft."""
from pathlib import Path

import numpy as np
import pytest

from splatcraft.config import SplatCraftConfig
from splatcraft.utils.gpu import detect_gpu
from splatcraft.utils.splat_ply import (
    count_gaussians,
    read_means_and_opacity,
    validate_gaussian_ply,
)
from splatcraft.utils.vrchat import Platform, report_world_asset


class TestConfig:
    def test_defaults(self):
        cfg = SplatCraftConfig(input_dir=Path("photos"))
        assert cfg.mode == "both"
        assert cfg.iterations == 30_000

    def test_derived_paths_live_under_output_dir(self, tmp_path):
        cfg = SplatCraftConfig(input_dir=tmp_path / "in", output_dir=tmp_path / "out")
        assert cfg.work_dir.parent == cfg.output_dir
        assert cfg.colmap_dir.parent == cfg.work_dir
        assert cfg.package_dir == cfg.output_dir / "vrchat_package"

    def test_ensure_dirs_creates_everything(self, tmp_path):
        cfg = SplatCraftConfig(input_dir=tmp_path / "in", output_dir=tmp_path / "out")
        cfg.ensure_dirs()
        for d in (cfg.output_dir, cfg.colmap_dir, cfg.gaussians_dir,
                  cfg.mesh_dir, cfg.package_dir):
            assert d.is_dir()

    def test_platform_maps_onto_the_vrchat_enum(self):
        """The CLI passes a Literal string; the reporter takes an enum."""
        cfg = SplatCraftConfig(input_dir=Path("photos"), platform="quest")
        assert Platform(cfg.platform) is Platform.QUEST


class TestWorldAssetReport:
    """The report replaced an avatar-rank check that was scoring the wrong thing against
    the wrong table. These tests pin down the two properties that matter: it counts the
    splat, and it never invents a verdict."""

    def test_a_modest_pc_asset_draws_no_warnings(self):
        report = report_world_asset(
            triangles=30_000, gaussians=400_000,
            file_bytes={"gaussians.ply": 90 * 1_048_576, "mesh.obj": 2_000_000},
            platform=Platform.PC,
        )
        assert report.warnings == []
        assert report.triangles == 30_000
        assert report.gaussians == 400_000

    def test_the_splat_is_counted_not_just_the_mesh(self):
        """The old check called a 30k mesh 'excellent' while ignoring the half-million
        Gaussians travelling next to it. This is the regression test for that."""
        report = report_world_asset(
            triangles=30_000, gaussians=5_000_000,
            file_bytes={"gaussians.ply": 100 * 1_048_576},
            platform=Platform.PC,
        )
        assert any("Gaussians" in w for w in report.warnings)

    def test_a_ply_over_the_download_cap_is_called_a_wall(self):
        report = report_world_asset(
            triangles=1_000, gaussians=500_000,
            file_bytes={"gaussians.ply": 130 * 1_048_576},
            platform=Platform.QUEST,
        )
        assert any("cannot be uploaded" in w for w in report.warnings)

    def test_quest_is_stricter_than_pc(self):
        args = dict(
            triangles=50_000, gaussians=500_000,
            file_bytes={"gaussians.ply": 120 * 1_048_576},
        )
        assert report_world_asset(platform=Platform.PC, **args).warnings == []
        assert report_world_asset(platform=Platform.QUEST, **args).warnings

    def test_total_size_sums_the_files(self):
        report = report_world_asset(
            triangles=0, gaussians=0,
            file_bytes={"a": 1_048_576, "b": 3 * 1_048_576},
            platform=Platform.PC,
        )
        assert report.total_mb == pytest.approx(4.0)


def _write_ply(path: Path, header_props: list[str], rows: list[tuple]) -> Path:
    """Minimal ASCII .ply writer, so the reader tests need no trained model."""
    lines = [
        "ply", "format ascii 1.0", f"element vertex {len(rows)}",
        *[f"property float {p}" for p in header_props],
        "end_header",
        *[" ".join(str(v) for v in row) for row in rows],
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


class TestSplatPly:
    PROPS = ["x", "y", "z", "opacity", "scale_0", "rot_0"]

    def test_validate_accepts_a_real_splat(self, tmp_path):
        ply = _write_ply(tmp_path / "g.ply", self.PROPS, [(0, 0, 0, 2.0, 1, 1)])
        assert validate_gaussian_ply(ply) == 1

    def test_validate_rejects_a_plain_point_cloud(self, tmp_path):
        """COLMAP's sparse_pc.ply has x/y/z but is not a splat -- it must not ship."""
        ply = _write_ply(tmp_path / "pc.ply", ["x", "y", "z"], [(0, 0, 0)])
        with pytest.raises(ValueError, match="missing Gaussian properties"):
            validate_gaussian_ply(ply)

    def test_validate_rejects_an_empty_splat(self, tmp_path):
        ply = _write_ply(tmp_path / "empty.ply", self.PROPS, [])
        with pytest.raises(ValueError, match="0 Gaussians"):
            validate_gaussian_ply(ply)

    def test_count_gaussians(self, tmp_path):
        ply = _write_ply(
            tmp_path / "g.ply", self.PROPS,
            [(i, 0, 0, 1.0, 1, 1) for i in range(7)],
        )
        assert count_gaussians(ply) == 7

    def test_count_gaussians_on_a_missing_file_is_zero(self, tmp_path):
        assert count_gaussians(tmp_path / "nope.ply") == 0

    def test_opacity_is_passed_through_the_sigmoid(self, tmp_path):
        """The .ply stores the raw logit; a 0.0 logit is alpha 0.5, not alpha 0.0."""
        ply = _write_ply(
            tmp_path / "g.ply", self.PROPS,
            [(0, 0, 0, 0.0, 1, 1), (1, 2, 3, -100.0, 1, 1), (4, 5, 6, 100.0, 1, 1)],
        )
        xyz, alpha = read_means_and_opacity(ply)

        assert xyz.shape == (3, 3)
        np.testing.assert_allclose(xyz[1], [1, 2, 3])
        np.testing.assert_allclose(alpha, [0.5, 0.0, 1.0], atol=1e-6)
        assert np.all((alpha >= 0.0) & (alpha <= 1.0))


class TestGPU:
    def test_detect_gpu_returns_none_or_a_populated_gpuinfo(self):
        gpu = detect_gpu()
        if gpu is None:
            pytest.skip("no NVIDIA GPU on this machine")
        assert gpu.name
        assert gpu.vram_total_mb > 0
        assert gpu.vram_free_mb <= gpu.vram_total_mb
