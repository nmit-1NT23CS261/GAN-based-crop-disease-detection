from flask import Flask, request, jsonify
import torch
import numpy as np
import psutil
import torch.nn as nn
from PIL import Image
import numpy as np
import os
import uuid
import gc
import traceback

from huggingface_hub import hf_hub_download

app = Flask(__name__)

# ================= DEVICE AND SETTINGS =================

device = torch.device("cpu")

nz = 100
ngf = 64

HF_REPO_ID = "Vinay-21092004/gan-crop-disease-models"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
GENERATED_DIR = os.path.join(BASE_DIR, "static", "generated")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(GENERATED_DIR, exist_ok=True)

# ================= GAN MODEL FILES =================

gan_files = {
    "Arecanut Bud Borer": "arecanut_bud_borer_gan.pt",
    "Arecanut Yellow Leaf Disease": "arecanut_yellow_leaf_gan.pt",
    "Tomato Bacterial Spot": "tomato_bacterial_spot_gan.pt",
    "Tomato Late Blight": "tomato_late_blight_gan.pt",
    "Tomato Leaf Mold": "tomato_leaf_mold_gan.pt"
}

# ================= OLD GENERATOR =================

class OldGenerator(nn.Module):

    def __init__(self):
        super().__init__()

        self.main = nn.Sequential(
            nn.ConvTranspose2d(nz, 1024, 4, 1, 0, bias=False),
            nn.BatchNorm2d(1024),
            nn.ReLU(True),

            nn.ConvTranspose2d(1024, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),

            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, x):
        return self.main(x)


# ================= NEW GENERATOR =================

class NewGenerator(nn.Module):

    def __init__(self):
        super().__init__()

        self.main = nn.Sequential(
            nn.ConvTranspose2d(nz, ngf * 16, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 16),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 16, ngf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False),
            nn.Tanh()
        )

    def forward(self, x):
        return self.main(x)


# ================= LAZY MODEL LOADING =================

gan_model = None
loaded_gan_disease = None


def load_gan_model(disease):

    global gan_model, loaded_gan_disease

    if disease not in gan_files:
        raise ValueError(f"No GAN model available for {disease}")

    if gan_model is not None:
        del gan_model
        gan_model = None
        loaded_gan_disease = None
        gc.collect()

    filename = gan_files[disease]

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=filename,
        local_dir=MODEL_DIR
    )

    model = None

    try:
        model = NewGenerator().to(device)

        model.load_state_dict(
            torch.load(model_path, map_location=device)
        )

        print(f"Loaded NEW GAN for {disease}", flush=True)

    except Exception as new_error:

        if model is not None:
            del model

        model = None
        gc.collect()

        try:
            model = OldGenerator().to(device)

            model.load_state_dict(
                torch.load(model_path, map_location=device)
            )

            print(f"Loaded OLD GAN for {disease}", flush=True)

        except Exception as old_error:

            if model is not None:
                del model

            gc.collect()

            raise RuntimeError(
                f"GAN loading failed. "
                f"NewGenerator: {new_error}. "
                f"OldGenerator: {old_error}"
            )

    model.eval()

    gan_model = model
    loaded_gan_disease = disease

    return gan_model


# ================= HEALTH CHECK =================

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "GAN service is running"
    })


# ================= GENERATE IMAGE =================

@app.route("/generate", methods=["POST"])
def generate():

    global gan_model, loaded_gan_disease

    noise = None
    fake_image = None
    generator = None

    try:

        data = request.get_json(silent=True) or {}
        disease = data.get("disease")

        if not disease:
            return jsonify({"error": "Disease is required"}), 400

        if disease not in gan_files:
            return jsonify({"error": "Invalid disease"}), 400

        print(f"Generating image for: {disease}", flush=True)

        generator = load_gan_model(disease)
        process = psutil.Process(os.getpid())
        print(
            f"MEMORY AFTER GAN LOAD: {process.memory_info().rss / (1024 * 1024):.2f} MB",
            flush=True
        )

        with torch.inference_mode():

            noise = torch.randn(
                1, nz, 1, 1, device=device
            )

            fake_image = generator(noise)
            print(
                f"MEMORY DURING GAN GENERATION: {process.memory_info().rss / (1024 * 1024):.2f} MB",
                flush=True
            )

            image_tensor = fake_image[0].detach().cpu()

            image_tensor = (
                (image_tensor + 1) / 2
            ).clamp(0, 1)

            image_array = (
                image_tensor.permute(1, 2, 0).numpy() * 255
            ).astype(np.uint8)

            image = Image.fromarray(image_array)

            filename = f"{uuid.uuid4().hex}.png"
            filepath = os.path.join(GENERATED_DIR, filename)

            image.save(filepath)
            image.close()

        image_url = (
            request.host_url.rstrip("/")
            + "/static/generated/"
            + filename
        )

        print("GAN image generated successfully", flush=True)

        return jsonify({
            "generated_image": image_url
        }), 200

    except Exception as e:

        print("GAN Generation Error:", str(e), flush=True)
        traceback.print_exc()

        return jsonify({"error": str(e)}), 500

    finally:

        if noise is not None:
            del noise

        if fake_image is not None:
            del fake_image

        if generator is not None:
            del generator

        gan_model = None
        loaded_gan_disease = None

        gc.collect()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)