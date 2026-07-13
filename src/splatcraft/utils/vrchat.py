"""What a VRChat *world* is actually judged on.

This module used to score the mesh against VRChat's **avatar** performance-ranking tables
and stamp the verdict -- `"rank": "excellent", "passes": true` -- into metadata.json and
the packaged README. Two things were wrong with that.

The ranking system applies to avatars. This pipeline builds a world, and VRChat does not
rank world geometry at all; the tables simply do not apply.

Worse, it counted only the mesh's triangles. The thing that actually costs a headset its
frame time here is the *splat* -- half a million Gaussians and 127MB of it -- which the
report never mentioned. A 30k-triangle mesh travelling next to that was being certified
"excellent", which is the most misleading line the package contained.

So: report, don't rank. Emit the numbers a human can act on, warn only where we are
genuinely sure, and name the one authority on the question that matters -- the download
size the VRChat SDK's build panel reports, which is knowable only once Unity has actually
built the world.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Platform(Enum):
    PC = "pc"
    QUEST = "quest"


@dataclass(frozen=True)
class PlatformBudget:
    """The limits we can actually stand behind, per platform.

    `max_download_mb` is VRChat's cap on the built world. We cannot check it from here --
    what lands on disk is a .ply and a .png, and what VRChat weighs is what Unity built out
    of them -- so it is here to be quoted to the user, not to gate on.
    """

    max_download_mb: int
    # No hard limit exists for world geometry; this is a sane ceiling, not a rule.
    soft_max_triangles: int
    # Gaussians a GPU of this class can plausibly sort and blend each frame. Deliberately
    # rough: the real number depends on the headset, the resolution and how much of the
    # splat is on screen. Crossing it is a reason to look, not a failure.
    soft_max_gaussians: int


PLATFORM_BUDGETS = {
    Platform.PC: PlatformBudget(
        max_download_mb=1_000, soft_max_triangles=100_000, soft_max_gaussians=1_500_000,
    ),
    # Quest runs a mobile GPU and has a far tighter download cap. A splat sized for PC has
    # no chance there; this is the one place we are confident enough to say so outright.
    Platform.QUEST: PlatformBudget(
        max_download_mb=100, soft_max_triangles=30_000, soft_max_gaussians=200_000,
    ),
}


@dataclass
class WorldAssetReport:
    """The measured facts about a packaged world asset. No verdict, no rank."""

    platform: Platform
    triangles: int
    gaussians: int
    file_bytes: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(self.file_bytes.values())

    @property
    def total_mb(self) -> float:
        return self.total_bytes / 1_048_576


def report_world_asset(
    triangles: int,
    gaussians: int,
    file_bytes: dict[str, int],
    platform: Platform = Platform.PC,
) -> WorldAssetReport:
    """Measure a packaged asset and warn where we are sure something is wrong."""
    budget = PLATFORM_BUDGETS[platform]
    report = WorldAssetReport(
        platform=platform,
        triangles=triangles,
        gaussians=gaussians,
        file_bytes=dict(file_bytes),
    )

    if triangles > budget.soft_max_triangles:
        report.warnings.append(
            f"Mesh is {triangles:,} triangles, over the {budget.soft_max_triangles:,} "
            f"we treat as a sane ceiling for {platform.value}. Not a VRChat rule."
        )

    if gaussians > budget.soft_max_gaussians:
        report.warnings.append(
            f"{gaussians:,} Gaussians is a lot for {platform.value} "
            f"(~{budget.soft_max_gaussians:,} is where we would start worrying). "
            f"The importer's SH-band and multi-pass options are the knobs for this."
        )

    # The one size claim worth making from here: the raw .ply alone already exceeds what
    # the whole built world is allowed to weigh. Unity will not shrink it enough to save
    # this, so it is a wall, not a warning.
    ply_mb = file_bytes.get("gaussians.ply", 0) / 1_048_576
    if ply_mb > budget.max_download_mb:
        report.warnings.append(
            f"gaussians.ply alone is {ply_mb:.0f}MB, over {platform.value}'s "
            f"{budget.max_download_mb}MB world download cap. This cannot be uploaded "
            f"as-is -- cut the Gaussian count or the SH degree."
        )

    return report
