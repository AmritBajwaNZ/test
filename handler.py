import base64
import io
from typing import List

import runpod
import torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

# ---------- MODEL LOAD (runs once when the container starts) ----------

print("Loading Qwen-Image-Edit-2509 pipeline...")
pipe = QwenImageEditPlusPipeline.from_pretrained(
    "Qwen/Qwen-Image-Edit-2509",
    torch_dtype=torch.bfloat16,          # good balance for modern GPUs
)
pipe.to("cuda")
pipe.set_progress_bar_config(disable=True)
print("Qwen pipeline loaded on CUDA.")


def decode_images_b64(images_b64: List[str]) -> List[Image.Image]:
    """Decode a list of base64 PNG/JPEG strings into PIL images."""
    result = []
    for img_b64 in images_b64:
        img_bytes = base64.b64decode(img_b64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        result.append(img)
    return result


def encode_image_b64(img: Image.Image) -> str:
    """Encode a PIL image to base64 PNG string."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------- RUNPOD HANDLER (runs once per API call) ----------

def handler(job):
    """
    Expected input JSON:

    {
      "input": {
        "prompt": "edit instruction text",
        "images": ["<base64 image 1>", "<optional base64 image 2>", ...],
        "negative_prompt": "optional",
        "num_inference_steps": 40,
        "guidance_scale": 1.0,
        "true_cfg_scale": 4.0
      }
    }
    """
    inp = job.get("input", {}) or {}

    prompt = inp.get("prompt")
    images_b64 = inp.get("images")

    if not prompt or not images_b64:
        return {
            "error": "Missing 'prompt' or 'images' in input. "
                     "Example: {\"input\": {\"prompt\": \"...\", \"images\": [\"<base64>\"]}}"
        }

    # Optional parameters with sane defaults
    negative_prompt = inp.get("negative_prompt", " ")
    num_inference_steps = int(inp.get("num_inference_steps", 40))
    guidance_scale = float(inp.get("guidance_scale", 1.0))
    true_cfg_scale = float(inp.get("true_cfg_scale", 4.0))
    num_images_per_prompt = int(inp.get("num_images_per_prompt", 1))

    # Decode base64 images → PIL
    pil_images = decode_images_b64(images_b64)

    # Build pipeline inputs (supports 1–3 images)
    pipe_inputs = {
        "image": pil_images,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "true_cfg_scale": true_cfg_scale,
        "num_images_per_prompt": num_images_per_prompt,
    }

    # Run inference
    with torch.inference_mode():
        out = pipe(**pipe_inputs)

    out_images = out.images  # list of PIL images

    # Encode outputs as base64 PNGs
    out_b64_list = [encode_image_b64(img) for img in out_images]

    # Runpod expects us to return something JSON-serializable
    return {
        "images": out_b64_list
    }


# REQUIRED for Runpod Serverless
runpod.serverless.start({"handler": handler})
