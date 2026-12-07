from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
from torchvision import transforms, utils as vutils
from PIL import Image
import os
import uuid
import json
import gc
import traceback

from huggingface_hub import hf_hub_download
# ================= CPU OPTIMIZATION =================

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

print("PyTorch CPU threads optimized", flush=True)


app = Flask(__name__)

# ================= UPLOAD SETTINGS =================

app.config['MAX_CONTENT_LENGTH'] = 15 * 1024 * 1024  # 15 MB


# ================= DEVICE =================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device, flush=True)


# ================= STORE LAST PREDICTION =================

last_prediction = None


# ================= GAN SETTINGS =================

nz = 100
ngf = 64


# ================= CNN CLASSIFIER =================

class CNN(nn.Module):

    def __init__(self, num_classes=5):

        super(CNN, self).__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256 * 8 * 8, 512),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(512, num_classes)
        )

    def forward(self, x):

        x = self.conv(x)

        x = self.fc(x)

        return x


# =========================================================
# OLD GAN GENERATOR (64x64)
# =========================================================

class OldGenerator(nn.Module):

    def __init__(self):

        super().__init__()

        self.main = nn.Sequential(

            nn.ConvTranspose2d(
                nz, 1024, 4, 1, 0, bias=False
            ),
            nn.BatchNorm2d(1024),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                1024, 512, 4, 2, 1, bias=False
            ),
            nn.BatchNorm2d(512),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                512, 256, 4, 2, 1, bias=False
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                256, 128, 4, 2, 1, bias=False
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                128, 64, 4, 2, 1, bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                64, 3, 4, 2, 1, bias=False
            ),

            nn.Tanh()
        )

    def forward(self, x):

        return self.main(x)


# =========================================================
# NEW GAN GENERATOR (128x128)
# =========================================================

class NewGenerator(nn.Module):

    def __init__(self):

        super().__init__()

        self.main = nn.Sequential(

            nn.ConvTranspose2d(
                nz, ngf * 16, 4, 1, 0, bias=False
            ),
            nn.BatchNorm2d(ngf * 16),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                ngf * 16, ngf * 8, 4, 2, 1, bias=False
            ),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                ngf * 8, ngf * 4, 4, 2, 1, bias=False
            ),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                ngf * 4, ngf * 2, 4, 2, 1, bias=False
            ),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                ngf * 2, ngf, 4, 2, 1, bias=False
            ),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                ngf, 3, 4, 2, 1, bias=False
            ),

            nn.Tanh()
        )

    def forward(self, x):

        return self.main(x)


# ================= IMAGE TRANSFORM =================

transform = transforms.Compose([

    transforms.Resize((128, 128)),

    transforms.ToTensor(),

    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])


# ================= PROJECT PATHS =================

current_dir = os.path.dirname(
    os.path.abspath(__file__)
)

project_root = os.path.dirname(current_dir)

model_folder = os.path.join(
    project_root,
    "model"
)

print(
    f"Looking for models in: {model_folder}",
    flush=True
)


# ================= DOWNLOAD MODELS FROM HUGGING FACE =================

HF_REPO_ID = "Vinay-21092004/gan-crop-disease-models"

os.makedirs(model_folder, exist_ok=True)

model_files = [
    "saved_model.pt",
    "arecanut_bud_borer_gan.pt",
    "arecanut_yellow_leaf_gan.pt",
    "tomato_bacterial_spot_gan.pt",
    "tomato_late_blight_gan.pt",
    "tomato_leaf_mold_gan.pt"
]

for filename in model_files:

    print(
        f"Downloading {filename} from Hugging Face...",
        flush=True
    )

    hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=filename,
        local_dir=model_folder
    )

print(
    "All model files downloaded successfully!",
    flush=True
)


# ================= LOAD CLASS NAMES =================

class_file = os.path.join(
    model_folder,
    "class_names.json"
)

with open(class_file, "r") as f:

    class_names = json.load(f)

class_names = {
    int(k): v for k, v in class_names.items()
}

print(
    "Class Names Loaded Successfully!",
    flush=True
)


# ================= LOAD CNN MODEL =================

cnn_model_path = os.path.join(
    model_folder,
    "saved_model.pt"
)

cnn_model = CNN(num_classes=5).to(device)

cnn_model.load_state_dict(
    torch.load(
        cnn_model_path,
        map_location=device
    )
)

cnn_model.eval()

print(
    "CNN Model Loaded Successfully!",
    flush=True
)


# ================= LAZY LOAD GAN MODELS =================

gan_files = {

    "Arecanut Bud Borer":
        "arecanut_bud_borer_gan.pt",

    "Arecanut Yellow Leaf Disease":
        "arecanut_yellow_leaf_gan.pt",

    "Tomato Bacterial Spot":
        "tomato_bacterial_spot_gan.pt",

    "Tomato Late Blight":
        "tomato_late_blight_gan.pt",

    "Tomato Leaf Mold":
        "tomato_leaf_mold_gan.pt"
}

gan_model = None

loaded_gan_disease = None


def load_gan_model(disease):

    global gan_model, loaded_gan_disease

    if disease not in gan_files:

        raise ValueError(
            f"No GAN model available for {disease}"
        )

    # Reuse the currently loaded model
    if (
        gan_model is not None
        and loaded_gan_disease == disease
    ):

        return gan_model

    # Release previous GAN model
    if gan_model is not None:

        del gan_model

        gan_model = None

        loaded_gan_disease = None

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

    gan_path = os.path.join(
        model_folder,
        gan_files[disease]
    )

    if not os.path.exists(gan_path):

        raise FileNotFoundError(
            f"GAN file not found: {gan_path}"
        )

    # Try NEW GENERATOR
    try:

        model = NewGenerator().to(device)

        model.load_state_dict(
            torch.load(
                gan_path,
                map_location=device
            )
        )

        print(
            f"Loaded NEW GAN for {disease}",
            flush=True
        )

    except Exception as new_error:

        try:

            del model

        except UnboundLocalError:

            pass

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

        # Try OLD GENERATOR
        try:

            model = OldGenerator().to(device)

            model.load_state_dict(
                torch.load(
                    gan_path,
                    map_location=device
                )
            )

            print(
                f"Loaded OLD GAN for {disease}",
                flush=True
            )

        except Exception as old_error:

            raise RuntimeError(
                f"Could not load GAN for {disease}. "
                f"NewGenerator: {new_error}. "
                f"OldGenerator: {old_error}"
            )

    model.eval()

    gan_model = model

    loaded_gan_disease = disease

    return gan_model


# ================= HOME ROUTE =================

@app.route('/')
def home():

    return render_template('index.html')


# ================= PREDICT ROUTE =================

@app.route('/predict', methods=['POST'])
def predict():

    global last_prediction

    if 'file' not in request.files:

        return jsonify({
            'error': 'No file uploaded'
        }), 400

    file = request.files['file']

    if not file or file.filename == '':

        return jsonify({
            'error': 'Please select an image'
        }), 400

    try:

        print(
            "Prediction request received",
            flush=True
        )

        # Read and validate uploaded image
        image = Image.open(file.stream)

        image.load()

        image = image.convert('RGB')

        print(
            f"Image loaded successfully: {image.size}",
            flush=True
        )

        # Preprocess image
        image_tensor = transform(image)\
            .unsqueeze(0)\
            .to(device)

        # Perform CNN prediction
        with torch.inference_mode():

            output = cnn_model(image_tensor)

            probabilities = torch.softmax(
                output,
                dim=1
            )

            confidence, predicted = torch.max(
                probabilities,
                1
            )

        prediction = class_names[
            predicted.item()
        ]

        confidence_score = round(
            confidence.item() * 100,
            2
        )

        last_prediction = prediction

        print(
            f"Prediction successful: {prediction}, "
            f"Confidence: {confidence_score}%",
            flush=True
        )

        return jsonify({

            'prediction': prediction,

            'confidence': confidence_score

        }), 200

    except Exception as e:

        print(
            "PREDICTION ERROR:",
            str(e),
            flush=True
        )

        traceback.print_exc()

        return jsonify({

            'error': str(e)

        }), 500


# ================= UPLOAD SIZE ERROR HANDLER =================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        'error':
        'Image is too large. Please upload an image smaller than 15 MB.'

    }), 413


# ================= GENERATE ROUTE =================

@app.route('/generate', methods=['GET'])
def generate():

    global last_prediction

    if last_prediction is None:

        return jsonify({

            'error': 'Predict disease first'

        })

    try:

        # Load only the GAN for the predicted disease
        gan_model = load_gan_model(last_prediction)

        with torch.no_grad():

            noise = torch.randn(
                1,
                nz,
                1,
                1
            ).to(device)

            fake_image = gan_model(noise)

            static_folder = os.path.join(
                current_dir,
                "static",
                "generated"
            )

            os.makedirs(
                static_folder,
                exist_ok=True
            )

            filename = f"{uuid.uuid4().hex}.png"

            filepath = os.path.join(
                static_folder,
                filename
            )

            web_path = (
                f"/static/generated/{filename}"
            )

            vutils.save_image(
                fake_image,
                filepath,
                normalize=True
            )

        return jsonify({

            'generated_image': web_path

        })

    except Exception as e:

        print(
            "GAN Generation Error:",
            flush=True
        )

        traceback.print_exc()

        return jsonify({

            'error': str(e)

        }), 500


# ================= RUN APP =================

if __name__ == '__main__':

    print("\n" + "=" * 50)

    print("Starting Flask Server...")

    print(
        "Open Browser: "
        "http://127.0.0.1:5000"
    )

    print("=" * 50 + "\n")

    app.run(debug=True)