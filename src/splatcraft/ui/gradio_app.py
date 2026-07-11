"""Gradio web UI for SplatCraft."""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

log = logging.getLogger(__name__)


def launch(port: int = 7860, share: bool = False) -> None:
    """Launch the Gradio app."""
    import gradio as gr

    from splatcraft.config import SplatCraftConfig
    from splatcraft.pipeline import run_pipeline

    def run(input_files, mode, iterations, platform, rank, progress=gr.Progress()):
        if not input_files:
            return "No files uploaded", None

        work_dir = Path(tempfile.mkdtemp(prefix="splatcraft_"))
        # Keep the output out of the input dir, or COLMAP re-ingests its own artifacts.
        input_dir = work_dir / "input"
        output_dir = work_dir / "output"
        input_dir.mkdir()

        # gr.File(file_count="multiple") hands back a list of paths (str), not objects.
        for f in input_files:
            src = Path(f)
            shutil.copy2(src, input_dir / src.name)

        cfg = SplatCraftConfig(
            input_dir=input_dir,
            output_dir=output_dir,
            mode=mode,
            iterations=int(iterations),
            platform=platform,
            rank=rank,
        )

        progress(0, desc=f"Building from {len(input_files)} photos...")
        try:
            pkg_dir = run_pipeline(cfg)
        except Exception as e:
            log.exception("Pipeline failed")
            return f"Error: {e}", None

        return f"Success! Package at: {pkg_dir}", str(pkg_dir)

    with gr.Blocks(title="SplatCraft") as demo:
        gr.Markdown("# SplatCraft\nPhoto -> 3D Gaussian Splatting -> VRChat Asset")

        with gr.Row():
            with gr.Column():
                files = gr.File(
                    label="Upload Photos", file_count="multiple", file_types=["image"],
                )
                mode = gr.Radio(["splat", "mesh", "both"], value="both", label="Mode")
                iterations = gr.Slider(
                    1000, 100000, value=30000, step=1000, label="Iterations",
                )
                platform = gr.Radio(["pc", "quest"], value="pc", label="Platform")
                rank = gr.Radio(
                    ["excellent", "good", "medium", "poor"], value="good", label="Quality",
                )
                btn = gr.Button("Build", variant="primary")

            with gr.Column():
                output_text = gr.Textbox(label="Status")
                output_path = gr.Textbox(label="Output Path")

        btn.click(
            run,
            inputs=[files, mode, iterations, platform, rank],
            outputs=[output_text, output_path],
        )

    # Training runs for minutes to hours; without a queue it blocks the HTTP worker
    # and the browser gives up long before the build finishes.
    demo.queue().launch(server_port=port, share=share)
