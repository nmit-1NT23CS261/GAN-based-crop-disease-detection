from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import json
import gc
import traceback
import requests
import psutil

from huggingface_hub import hf_hub_download


# ================= CPU OPTIMIZATION =================

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

print("PyTorch CPU threads optimized", flush=True)


# ================= FLASK APP =================

app = Flask(__name__)

app.config['MAX_CONTENT_LENGTH'] = 15 * 1024 * 1024


# ================= DEVICE =================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device, flush=True)


# ================= GAN SERVICE URL =================

GAN_SERVICE_URL = "https://crop-disease-gan-service.onrender.com"


# ================= LAST PREDICTION =================

last_prediction = None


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

os.makedirs(model_folder, exist_ok=True)

print(
    f"Looking for models in: {model_folder}",
    flush=True
)


# ================= HUGGING FACE SETTINGS =================

HF_REPO_ID = "Vinay-21092004/gan-crop-disease-models"


# ================= DOWNLOAD CNN MODEL =================

print("Downloading CNN model...", flush=True)

cnn_model_path = hf_hub_download(
    repo_id=HF_REPO_ID,
    filename="saved_model.pt",
    local_dir=model_folder
)

print("CNN model downloaded successfully!", flush=True)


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

print("Class Names Loaded Successfully!", flush=True)


# ================= LOAD CNN MODEL =================

cnn_model = CNN(num_classes=5).to(device)

cnn_model.load_state_dict(
    torch.load(
        cnn_model_path,
        map_location=device
    )
)

cnn_model.eval()

print("CNN Model Loaded Successfully!", flush=True)


# ================= MEMORY MONITORING =================

process = psutil.Process(os.getpid())

print(
    f"MEMORY AFTER CNN LOAD: "
    f"{process.memory_info().rss / (1024 * 1024):.2f} MB",
    flush=True
)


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

    image_tensor = None
    image = None

    try:

        print("Prediction request received", flush=True)

        image = Image.open(file.stream)

        image.load()

        image = image.convert('RGB')

        print(
            f"Image loaded successfully: {image.size}",
            flush=True
        )

        image_tensor = transform(image).unsqueeze(0).to(device)

        image.close()
        image = None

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

            prediction = class_names[predicted.item()]

            confidence_score = round(
                confidence.item() * 100,
                2
            )

        print(
            f"MEMORY DURING CNN PREDICTION: "
            f"{process.memory_info().rss / (1024 * 1024):.2f} MB",
            flush=True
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

        print("PREDICTION ERROR:", str(e), flush=True)

        traceback.print_exc()

        return jsonify({
            'error': str(e)
        }), 500

    finally:

        if image is not None:
            image.close()

        if image_tensor is not None:
            del image_tensor

        gc.collect()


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
        }), 400

    try:

        disease = last_prediction

        print(
            f"Sending disease to GAN service: {disease}",
            flush=True
        )

        response = requests.post(

            f"{GAN_SERVICE_URL}/generate",

            json={
                "disease": disease
            },

            timeout=300
        )

        try:

            result = response.json()

        except ValueError:

            return jsonify({
                'error': 'GAN service returned an invalid response'
            }), 502

        if response.status_code != 200:

            print(
                "GAN service error:",
                result,
                flush=True
            )

            return jsonify(result), response.status_code

        print(
            "GAN image generated successfully by separate service",
            flush=True
        )

        return jsonify(result), 200

    except requests.exceptions.Timeout:

        return jsonify({
            'error': 'GAN service timed out. Please try again.'
        }), 504

    except requests.exceptions.RequestException as e:

        print(
            "GAN SERVICE CONNECTION ERROR:",
            str(e),
            flush=True
        )

        return jsonify({
            'error': 'Could not connect to GAN service'
        }), 502

    except Exception as e:

        print(
            "GENERATION ERROR:",
            str(e),
            flush=True
        )

        traceback.print_exc()

        return jsonify({
            'error': str(e)
        }), 500


# ================= RUN APP =================

if __name__ == '__main__':

    print("\n" + "=" * 50)

    print("Starting Flask CNN Server...")

    print("Open Browser: http://127.0.0.1:5000")

    print("=" * 50 + "\n")

    app.run(
        debug=True,
        use_reloader=False
    )