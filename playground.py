"""Local GPU playground for a prepared PSF-4D scene."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent
PROMPTS = (
    "Give his clothes blue color",
    "Turn him into bronze statue",
    "Turn him into silver statue",
    "Turn him into Van Gogh's Painting",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--recon", type=Path, required=True)
    parser.add_argument("--t2v", type=Path, required=True)
    parser.add_argument("--backend-python", default=sys.executable,
                        help="Python executable from the PSF-4D environment")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    paths = [path.resolve() for path in (args.scene_dir, args.recon, args.t2v)]
    for path in paths:
        if not path.is_dir():
            parser.error(f"directory does not exist: {path}")
    import gradio as gr

    working = ROOT / "runs" / "playground"
    working.mkdir(parents=True, exist_ok=True)

    def generate(prompt):
        if not prompt or not prompt.strip():
            raise gr.Error("Enter an edit prompt.")
        out = Path(mkdtemp(prefix="edit-", dir=working))
        command = [
            args.backend_python, "scripts/edit_4d.py", "--scene_dir", str(paths[0]),
            "--recon", str(paths[1]), "--t2v", str(paths[2]), "--prompt", prompt.strip(),
            "--out", str(out),
        ]
        log = out / "run.log"
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
        renders = sorted(out.glob("renders_l*.mp4"), key=lambda path: int(path.stem.rsplit("l", 1)[1]))
        original = out / "renders_orig.mp4"
        if result.returncode or not original.is_file() or not renders:
            raise gr.Error(f"PSF-4D did not finish. See {log}.")
        return str(original), str(renders[-1]), f"Rendered comparison saved in {out}."

    with gr.Blocks(title="PSF-4D Playground") as demo:
        gr.Markdown("# PSF-4D local playground\nSelect or type a prompt to edit the prepared scene. "
                    "Full 4D reconstruction updates can take hours.")
        prompt = gr.Dropdown(list(PROMPTS), value=PROMPTS[0], allow_custom_value=True, label="Edit prompt")
        run = gr.Button("Generate 4D edit", variant="primary")
        with gr.Row():
            original = gr.Video(label="Original views", interactive=False)
            edited = gr.Video(label="Edited views", interactive=False)
        status = gr.Textbox(label="Run output", interactive=False)
        run.click(generate, prompt, [original, edited, status], concurrency_limit=1)
    demo.queue(max_size=3).launch(server_name="127.0.0.1", server_port=args.port,
                                  allowed_paths=[str(working)], share=False)


if __name__ == "__main__":
    main()
