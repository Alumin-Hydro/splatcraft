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
from splatcraft.utils.vrchat import (
    PerformanceRank,
    Platform,
    get_target_triangles,
    validate_for_vrchat,
)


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

    def test_platform_and_rank_map_onto_the_vrchat_enums(self):
        """The CLI passes Literal strings; the validator takes enums."""
        cfg = SplatCraftConfig(input_dir=Path("photos"), platform="quest", rank="excellent")
        assert Platform(cfg.platform) is Platform.QUEST
        assert PerformanceRank(cfg.rank) is PerformanceRank.EXCELLENT


class TestVRChatValidation:
    def test_excellent_pc(self):
        result = validate_for_vrchat(
            triangles=30_000, materials=4, bones=75,
            platform=Platform.PC, target_rank=PerformanceRank.EXCELLENT,
        )
        assert result.passes
        assert result.rank == PerformanceRank.EXCELLENT

    def test_exceeds_excellent(self):
        result = validate_for_vrchat(
            triangles=50_000, materials=4, bones=75,
            platform=Platform.PC, target_rank=PerformanceRank.EXCELLENT,
        )
        assert not result.passes
        assert result.issues

    def test_quest_limits(self):
        result = validate_for_vrchat(
            triangles=8_000, materials=3, bones=75,
            platform=Platform.QUEST, target_rank=PerformanceRank.GOOD,
        )
        assert result.passes

    def test_quest_is_stricter_than_pc(self):
        """70k triangles is fine on PC and hopeless on Quest."""
        args = dict(triangles=70_000, materials=1, bones=0, target_rank=PerformanceRank.GOOD)
        assert validate_for_vrchat(platform=Platform.PC, **args).passes
        assert not validate_for_vrchat(platform=Platform.QUEST, **args).passes

    def test_target_triangles(self):
        assert get_target_triangles(Platform.PC, PerformanceRank.GOOD) == 70_000
        assert get_target_triangles(Platform.QUEST, PerformanceRank.EXCELLENT) == 7_500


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
