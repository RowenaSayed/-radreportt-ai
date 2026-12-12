
# IMPORTANT: Import spaces before importing model_engine or torch
import spaces

import base64
import io
import tempfile
import time
import traceback
from pathlib import Path

import gradio as gr
import pandas as pd
from PIL import Image

from model_engine import (
    load_radreport_assets,
    run_study_analysis
)


# ==========================================
# Load RadReport AI Model
# ==========================================

print("Loading RadReport AI assets...")

ASSETS = load_radreport_assets()

# Register model with ZeroGPU at application startup
ASSETS["model"].to("cuda")

print("RadReport AI model registered successfully!")


# ==========================================
# Decode Grad-CAM Images
# ==========================================

def decode_image(encoded):

    if not encoded:
        return None

    image_bytes = base64.b64decode(encoded)

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    return image


# ==========================================
# Analyze Chest X-ray
# ==========================================

@spaces.GPU(duration=60)
def analyze_radiograph(frontal, lateral):

    if frontal is None:
        raise gr.Error(
            "Please upload a frontal chest X-ray."
        )

    start_time = time.perf_counter()

    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            frontal_path = Path(temp_dir) / "frontal.png"

            frontal.save(frontal_path)

            lateral_path = None

            if lateral is not None:

                lateral_path = Path(temp_dir) / "lateral.png"

                lateral.save(lateral_path)

            heatmap_path = Path(temp_dir) / "gradcam.png"

            # Run the original RadReport analysis pipeline
            result = run_study_analysis(
                frontal_path=str(frontal_path),
                lateral_path=(
                    str(lateral_path)
                    if lateral_path is not None
                    else None
                ),
                assets=ASSETS,
                heatmap_output_path=str(heatmap_path)
            )

            # Decode Grad-CAM overlays
            frontal_heatmap = decode_image(
                result.get("frontal_heatmap")
            )

            lateral_heatmap = decode_image(
                result.get("lateral_heatmap")
            )

            # Disease classification results
            probabilities = result.get(
                "probabilities",
                {}
            )

            disease_table = pd.DataFrame([
                {
                    "Disease": disease,
                    "Probability": probability
                }
                for disease, probability in probabilities.items()
            ])

            elapsed_time = time.perf_counter() - start_time

            status = (
                f"Analysis completed successfully. "
                f"Mode: {result.get('mode', 'N/A')} | "
                f"Time: {elapsed_time:.2f} seconds | "
                f"Needs review: {result.get('needs_review', False)}"
            )

            return (
                result.get("FINDINGS", ""),
                result.get("IMPRESSION", ""),
                result.get("patient_summary", ""),
                disease_table,
                frontal_heatmap,
                lateral_heatmap,
                result.get("disclaimer", ""),
                status
            )

    except gr.Error:
        raise

    except Exception as error:

        traceback.print_exc()

        raise gr.Error(
            f"Analysis failed: {type(error).__name__}: {error}"
        )


# ==========================================
# Gradio Interface
# ==========================================

with gr.Blocks(
    title="RadReport AI",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # RadReport AI

        ### AI-Powered Chest X-ray Report Generation

        Upload frontal and optional lateral chest X-rays
        to generate an AI-assisted radiology report.
        """
    )

    with gr.Row():

        frontal_input = gr.Image(
            label="Frontal Chest X-ray",
            type="pil"
        )

        lateral_input = gr.Image(
            label="Lateral Chest X-ray (Optional)",
            type="pil"
        )

    analyze_button = gr.Button(
        "Analyze Radiograph",
        variant="primary"
    )

    status_output = gr.Textbox(
        label="Analysis Status",
        interactive=False
    )

    gr.Markdown("## Generated Radiology Report")

    findings_output = gr.Textbox(
        label="Findings",
        lines=7,
        interactive=False
    )

    impression_output = gr.Textbox(
        label="Impression",
        lines=5,
        interactive=False
    )

    summary_output = gr.Textbox(
        label="Patient Summary",
        lines=4,
        interactive=False
    )

    gr.Markdown("## Disease Classification")

    disease_output = gr.Dataframe(
        headers=["Disease", "Probability"],
        label="Disease Probabilities",
        interactive=False
    )

    gr.Markdown("## Grad-CAM Visualization")

    with gr.Row():

        frontal_cam_output = gr.Image(
            label="Frontal Grad-CAM",
            type="pil"
        )

        lateral_cam_output = gr.Image(
            label="Lateral Grad-CAM",
            type="pil"
        )

    disclaimer_output = gr.Markdown()

    analyze_button.click(
        fn=analyze_radiograph,
        inputs=[
            frontal_input,
            lateral_input
        ],
        outputs=[
            findings_output,
            impression_output,
            summary_output,
            disease_output,
            frontal_cam_output,
            lateral_cam_output,
            disclaimer_output,
            status_output
        ]
    )


# ==========================================
# Launch Application
# ==========================================

demo.queue(
    default_concurrency_limit=1
)

demo.launch()
