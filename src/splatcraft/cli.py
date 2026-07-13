"""SplatCraft CLI — photo → 3DGS → VRChat asset."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.logging import RichHandler

# On a non-UTF-8 Windows console (cp936/GBK and friends) rich raises UnicodeEncodeError
# the first time it prints a box-drawing character or a check mark -- which means an
# error report can die while rendering, hiding the error it was trying to show.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(
    name="splatcraft",
    help="📸→🫧→🎮 Photo → 3D Gaussian Splatting → VRChat Asset",
    add_completion=False,
)
console = Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


@app.command()
def build(
    input_dir: Path = typer.Argument(..., help="Directory of photos, or a video file"),
    output: Path = typer.Option(Path("output"), "-o", "--output", help="Output directory"),
    mode: Literal["splat", "mesh", "both"] = typer.Option("both", "-m", "--mode"),
    iterations: int = typer.Option(30000, "-i", "--iterations"),
    frames: int = typer.Option(
        150, "-f", "--frames",
        help="Frames to pull from a video input (ignored for photo directories)",
    ),
    platform: Literal["pc", "quest"] = typer.Option("pc", "-p", "--platform"),
    sh_degree: int = typer.Option(
        3, "--sh-degree", min=0, max=3,
        help="Spherical harmonics degree. This is the .ply's size dial: a Gaussian costs "
             "17 floats plus 45/24/9/0 for degree 3/2/1/0, so degree 2 is ~2/3 the file "
             "and degree 0 is ~1/4 of it. Lower degrees lose view-dependent shading "
             "(gloss, specular) -- which a VRChat world may well not miss.",
    ),
    verbose: bool = typer.Option(False, "-v", "--verbose"),
) -> None:
    """Build a VRChat asset from photos or a video."""
    _setup_logging(verbose)

    if not input_dir.exists():
        console.print(f"[red]Input not found: {input_dir}[/red]")
        raise typer.Exit(1)

    from splatcraft.config import SplatCraftConfig
    from splatcraft.pipeline import run_pipeline

    cfg = SplatCraftConfig(
        input_dir=input_dir,
        output_dir=output,
        mode=mode,
        iterations=iterations,
        video_frames=frames,
        platform=platform,
        sh_degree=sh_degree,
        verbose=verbose,
    )

    try:
        pkg_dir = run_pipeline(cfg)
        console.print(f"\n[green]✓ Package ready at: {pkg_dir}[/green]")
    except Exception as e:
        console.print(f"\n[red]Pipeline failed: {e}[/red]")
        if verbose:
            console.print_exception()
        raise typer.Exit(1)


@app.command()
def check() -> None:
    """Check system dependencies."""
    _setup_logging(False)

    from splatcraft.utils.colmap import verify_colmap
    from splatcraft.utils.gpu import detect_gpu
    from splatcraft.utils.proc import find_executable

    console.print("\n[bold]SplatCraft Dependency Check[/bold]\n")
    ok = True

    def report(name: str, found: bool, detail: str = "", required: bool = True) -> None:
        nonlocal ok
        if found:
            console.print(f"  {name}: [green]OK[/green] {detail}")
        elif required:
            ok = False
            console.print(f"  {name}: [red]MISSING[/red] {detail}")
        else:
            console.print(f"  {name}: [yellow]missing (optional)[/yellow] {detail}")

    # Actually launch COLMAP -- a Windows install can sit on PATH and still fail to
    # start because its DLLs aren't reachable.
    colmap_ok, colmap_detail = verify_colmap()
    report("COLMAP", colmap_ok, colmap_detail)

    # The pipeline shells out to these for training and export -- without them
    # there is no Stage 2 and no .ply.
    for tool in ("ns-train", "ns-export"):
        try:
            report(tool, True, find_executable(tool))
        except FileNotFoundError:
            report(tool, False, "pip install nerfstudio")

    # coacd's console script has no .exe extension on Windows, so shutil.which()
    # can never see it. Import the module instead.
    for pkg, required in [
        ("torch", True), ("numpy", True), ("trimesh", True),
        # scipy backs trimesh.convex_hull (the collider's fallback path) and cv2 decodes
        # video inputs. Nothing else pulls either one in, and a build that is missing them
        # fails deep inside a stage rather than here.
        ("scipy", True), ("cv2", True),
        # xatlas and PIL bake the mesh's colour into a texture. Without them Stage 4
        # still writes a mesh, but Unity imports it grey.
        ("xatlas", True), ("PIL", True),
        ("open3d", True), ("plyfile", True), ("coacd", False), ("gradio", False),
    ]:
        try:
            __import__(pkg)
            report(f"python: {pkg}", True, required=required)
        except ImportError:
            report(f"python: {pkg}", False, required=required)

    gpu = detect_gpu()
    if gpu:
        report("GPU", True, f"{gpu.name}, {gpu.vram_free_mb:,}MB free")
    else:
        report("GPU", False, "no NVIDIA GPU detected; training requires CUDA")

    console.print()
    if not ok:
        console.print("[red]Some required dependencies are missing.[/red]\n")
        raise typer.Exit(1)
    console.print("[green]All required dependencies present.[/green]\n")


@app.command()
def gui(
    port: int = typer.Option(7860, "-p", "--port"),
    share: bool = typer.Option(False, "--share"),
) -> None:
    """Launch the Gradio web UI."""
    _setup_logging(False)
    try:
        import gradio  # noqa: F401
    except ImportError:
        console.print("[red]Gradio not installed. Run: pip install splatcraft[gui][/red]")
        raise typer.Exit(1)

    from splatcraft.ui.gradio_app import launch
    launch(port=port, share=share)


if __name__ == "__main__":
    app()
