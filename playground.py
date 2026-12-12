"""Local GPU playground for a prepared PSF-4D scene."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent
PROMPTS = (
    "Turn the man into a polished bronze statue. Preserve his pose, clothes shape, the countertop and the kitchen.",
    "Recolor only the shirt of the person cutting roast beef to saturated royal blue.",
    "Turn the person cooking spinach into a shiny silver statue.",
    "Render this scene as an oil painting in a Van Gogh style.",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--recon", type=Path, required=True)
    editor = parser.add_mutually_exclusive_group(required=True)
    editor.add_argument("--qwen-python", type=Path, help="Python executable with requirements-qwen21.txt")
    editor.add_argument("--t2v", type=Path, help="scene adaptation checkpoint for InstructPix2Pix")
    parser.add_argument("--qwen-model", help="local Qwen-Image 2.1 folder or compatible Hub model ID")
    parser.add_argument("--backend-python", default=sys.executable,
                        help="Python executable from the PSF-4D environment")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    scene, recon = args.scene_dir.resolve(), args.recon.resolve()
    checkpoint = args.t2v.resolve() if args.t2v else None
    inputs = [scene, recon]
    if checkpoint is not None:
        inputs.append(checkpoint)
    for path in inputs:
        if not path.is_dir():
            parser.error(f"directory does not exist: {path}")
    if args.qwen_python and not args.qwen_python.is_file():
        parser.error(f"Python executable does not exist: {args.qwen_python}")
    if args.qwen_model and not args.qwen_python:
        parser.error("--qwen-model requires --qwen-python")

    import gradio as gr

    working = ROOT / "runs" / "playground"
    working.mkdir(parents=True, exist_ok=True)

    def generate(prompt):
        if not prompt or not prompt.strip():
            raise gr.Error("Enter an edit prompt.")
        out = Path(mkdtemp(prefix="edit-", dir=working))
        command = [
            args.backend_python, "scripts/edit_4d.py", "--scene_dir", str(scene),
            "--recon", str(recon), "--t2v", str(checkpoint) if checkpoint else "none", "--prompt", prompt.strip(),
            "--out", str(out),
        ]
        if args.qwen_python:
            # Keep the virtualenv executable path, including its symlink to Python.
            command[2:2] = ["--config", "configs/edit_qwen21.yaml"]
            command.append(f"backbone_python={args.qwen_python.absolute()}")
            if args.qwen_model:
                model = Path(args.qwen_model)
                location = str(model.resolve()) if model.is_dir() else args.qwen_model
                command.append(f"backbone_model={location}")
        log = out / "run.log"
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
        renders = sorted(out.glob("renders_l*.mp4"), key=lambda path: int(path.stem.rsplit("l", 1)[1]))
        original = out / "renders_orig.mp4"
        if result.returncode or not original.is_file() or not renders:
            raise gr.Error(f"PSF-4D did not finish. See {log}.")
        return str(original), str(renders[-1]), f"Rendered comparison saved in {out}."

    model_name = "Qwen-Image 2.1" if args.qwen_python else "InstructPix2Pix"
    with gr.Blocks(title="PSF-4D Playground") as demo:
        gr.Markdown(f"# PSF-4D local playground\nEdit the prepared scene with {model_name}. "
                    "The job saves an updated Gaussian scene and a multi-camera preview.")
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
