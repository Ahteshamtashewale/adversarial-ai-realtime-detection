import os
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.models import ResNet18_Weights
from PIL import Image
import io
import base64
import numpy as np
import sqlite3
import hashlib
import hmac
import secrets
import threading
from pymongo import MongoClient
from datetime import datetime, timedelta
from pathlib import Path

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# Connect to local MongoDB if available; otherwise keep app running with in-memory fallback.
results_store = []
results_collection = None
mongo_uri = os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017/")
mongo_database = os.getenv("MONGO_DATABASE", "adversarial_ai_db")
mongo_client = MongoClient(mongo_uri, serverSelectionTimeoutMS=2000)
try:
    mongo_client.admin.command("ping")
    db = mongo_client[mongo_database]
    results_collection = db["attack_results"]
    print("Connected to MongoDB successfully!")
except Exception as exc:
    print(f"MongoDB unavailable; using in-memory result storage. {exc}")
    db = None

app = Flask(__name__)
CORS(app)

AUTH_DB_PATH = str(BASE_DIR / "auth_users.db")
AUTH_TOKEN_TTL = timedelta(hours=8)
active_tokens = {}
active_tokens_lock = threading.Lock()


def get_auth_db():
    connection = sqlite3.connect(AUTH_DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_auth_db():
    with get_auth_db() as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS users ("
            "username TEXT PRIMARY KEY COLLATE NOCASE, "
            "salt TEXT NOT NULL, password_hash TEXT NOT NULL, "
            "created_at TEXT NOT NULL)"
        )


initialize_auth_db()


@app.before_request
def require_authentication():
    if request.method == "OPTIONS" or request.path in {
        "/", "/auth/status", "/auth/register", "/auth/login", "/auth/logout"
    }:
        return None

    authorization = request.headers.get("Authorization", "")
    token = authorization.removeprefix("Bearer ").strip()
    if not token:
        return jsonify({"error": "Authentication required. Please log in."}), 401

    now = datetime.utcnow()
    with active_tokens_lock:
        for saved_token, (_, expires_at) in list(active_tokens.items()):
            if expires_at <= now:
                active_tokens.pop(saved_token, None)
        session = active_tokens.get(token)

    if session is None:
        return jsonify({"error": "Session expired or invalid. Please log in again."}), 401
    return None


@app.route("/auth/status", methods=["GET"])
def auth_status():
    with get_auth_db() as connection:
        user_count = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    return jsonify({"registration_open": True, "user_count": user_count})


@app.route("/auth/register", methods=["POST"])
def auth_register():
    payload = request.get_json(silent=True) or {}
    username = str(payload.get("username", "")).strip()
    password = str(payload.get("password", ""))
    if len(username) < 3 or len(username) > 64:
        return jsonify({"error": "Username must be between 3 and 64 characters."}), 400
    if len(password) < 8:
        return jsonify({"error": "Password must be at least 8 characters."}), 400

    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 310_000)
    try:
        with get_auth_db() as connection:
            connection.execute(
                "INSERT INTO users (username, salt, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (username, salt.hex(), password_hash.hex(), datetime.utcnow().isoformat()),
            )
    except sqlite3.IntegrityError:
        return jsonify({"error": "That username is already registered."}), 409

    return create_auth_session(username)


@app.route("/auth/login", methods=["POST"])
def auth_login():
    payload = request.get_json(silent=True) or {}
    username = str(payload.get("username", "")).strip()
    password = str(payload.get("password", ""))
    with get_auth_db() as connection:
        user = connection.execute(
            "SELECT username, salt, password_hash FROM users WHERE username = ?", (username,)
        ).fetchone()

    if user is None:
        return jsonify({"error": "Invalid username or password."}), 401
    candidate = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(user["salt"]), 310_000
    ).hex()
    if not hmac.compare_digest(candidate, user["password_hash"]):
        return jsonify({"error": "Invalid username or password."}), 401
    return create_auth_session(user["username"])


def create_auth_session(username):
    token = secrets.token_urlsafe(32)
    expires_at = datetime.utcnow() + AUTH_TOKEN_TTL
    with active_tokens_lock:
        active_tokens[token] = (username, expires_at)
    return jsonify({"token": token, "username": username, "expires_at": expires_at.isoformat()})


@app.route("/auth/logout", methods=["POST"])
def auth_logout():
    token = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
    with active_tokens_lock:
        active_tokens.pop(token, None)
    return jsonify({"ok": True})


def log_result(result):
    if results_collection is not None:
        try:
            results_collection.insert_one(result.copy())
            return
        except Exception as exc:
            print(f"MongoDB insert failed; falling back to memory. {exc}")
    results_store.append(result.copy())

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print("Loading model...")
weights = ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)
model = model.to(device)
model.eval()
categories = weights.meta["categories"]
preprocess = weights.transforms()
print("Model loaded successfully!")


@app.route('/')
def home():
    return "Adversarial AI Defense Platform - Backend is running!"


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
    
    top_prob, top_class = torch.max(probs, dim=0)
    
    return jsonify({
        "prediction": categories[top_class.item()],
        "confidence": round(top_prob.item() * 100, 2)
    })


@app.route('/attack/fgsm', methods=['POST'])
def fgsm_attack():
    file = request.files['image']
    epsilon = float(request.form.get('epsilon', 0.03))
    
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class = torch.max(probs, dim=0)
    clean_label = categories[top_class.item()]
    clean_conf = round(top_prob.item() * 100, 2)
    
    label = torch.tensor([top_class.item()]).to(device)
    img_tensor.requires_grad = True
    output = model(img_tensor)
    loss = nn.functional.cross_entropy(output, label)
    model.zero_grad()
    loss.backward()
    perturbed_image = img_tensor + epsilon * img_tensor.grad.data.sign()
    perturbed_image = torch.clamp(perturbed_image, -3, 3)
    
    with torch.no_grad():
        output_adv = model(perturbed_image)
        probs_adv = torch.nn.functional.softmax(output_adv[0], dim=0)
    top_prob_adv, top_class_adv = torch.max(probs_adv, dim=0)
    adv_label = categories[top_class_adv.item()]
    adv_conf = round(top_prob_adv.item() * 100, 2)
    
    result = {
        "clean_prediction": clean_label,
        "clean_confidence": clean_conf,
        "attack": "FGSM",
        "epsilon": epsilon,
        "adversarial_prediction": adv_label,
        "adversarial_confidence": adv_conf,
        "attack_successful": clean_label != adv_label,
        "timestamp": datetime.now().isoformat()
    }
    
    log_result(result)
    
    return jsonify(result)

def pgd_attack(model, image, label, epsilon=0.03, alpha=0.005, num_steps=20):
    original_image = image.clone().detach()
    perturbed = image.clone().detach()
    
    for step in range(num_steps):
        perturbed.requires_grad = True
        output = model(perturbed)
        loss = nn.functional.cross_entropy(output, label)
        model.zero_grad()
        loss.backward()
        
        grad_sign = perturbed.grad.data.sign()
        perturbed = perturbed.detach() + alpha * grad_sign
        
        perturbation = torch.clamp(perturbed - original_image, min=-epsilon, max=epsilon)
        perturbed = torch.clamp(original_image + perturbation, -3, 3)
    
    return perturbed


@app.route('/attack/pgd', methods=['POST'])
def pgd_attack_endpoint():
    file = request.files['image']
    epsilon = float(request.form.get('epsilon', 0.03))
    alpha = float(request.form.get('alpha', 0.005))
    num_steps = int(request.form.get('num_steps', 20))
    
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class = torch.max(probs, dim=0)
    clean_label = categories[top_class.item()]
    clean_conf = round(top_prob.item() * 100, 2)
    
    label = torch.tensor([top_class.item()]).to(device)
    pgd_image = pgd_attack(model, img_tensor.detach(), label, epsilon=epsilon, alpha=alpha, num_steps=num_steps)
    
    with torch.no_grad():
        output_adv = model(pgd_image)
        probs_adv = torch.nn.functional.softmax(output_adv[0], dim=0)
    top_prob_adv, top_class_adv = torch.max(probs_adv, dim=0)
    adv_label = categories[top_class_adv.item()]
    adv_conf = round(top_prob_adv.item() * 100, 2)
    
    result = {
        "clean_prediction": clean_label,
        "clean_confidence": clean_conf,
        "attack": "PGD",
        "epsilon": epsilon,
        "num_steps": num_steps,
        "adversarial_prediction": adv_label,
        "adversarial_confidence": adv_conf,
        "attack_successful": clean_label != adv_label,
        "timestamp": datetime.now().isoformat()
    }
    
    log_result(result)
    
    return jsonify(result)


import foolbox as fb

fmodel = fb.PyTorchModel(model, bounds=(-3, 3))


@app.route('/attack/deepfool', methods=['POST'])
def deepfool_attack_endpoint():
    file = request.files['image']
    epsilon = float(request.form.get('epsilon', 0.03))
    
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class = torch.max(probs, dim=0)
    clean_label = categories[top_class.item()]
    clean_conf = round(top_prob.item() * 100, 2)
    
    label = torch.tensor([top_class.item()]).to(device)
    attack_deepfool = fb.attacks.LinfDeepFoolAttack(steps=50)
    raw_advs, clipped_advs, success = attack_deepfool(fmodel, img_tensor.detach(), label, epsilons=epsilon)
    
    with torch.no_grad():
        output_adv = model(clipped_advs)
        probs_adv = torch.nn.functional.softmax(output_adv[0], dim=0)
    top_prob_adv, top_class_adv = torch.max(probs_adv, dim=0)
    adv_label = categories[top_class_adv.item()]
    adv_conf = round(top_prob_adv.item() * 100, 2)
    
    result = {
        "clean_prediction": clean_label,
        "clean_confidence": clean_conf,
        "attack": "DeepFool",
        "epsilon": epsilon,
        "adversarial_prediction": adv_label,
        "adversarial_confidence": adv_conf,
        "attack_successful": bool(success.item()),
        "timestamp": datetime.now().isoformat()
    }
    
    log_result(result)
    
    return jsonify(result)


@app.route('/attack/cw', methods=['POST'])
def cw_attack_endpoint():
    file = request.files['image']
    cw_epsilon = float(request.form.get('epsilon', 0.5))
    
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class = torch.max(probs, dim=0)
    clean_label = categories[top_class.item()]
    clean_conf = round(top_prob.item() * 100, 2)
    
    label = torch.tensor([top_class.item()]).to(device)
    attack_cw = fb.attacks.L2CarliniWagnerAttack(steps=100)
    raw_advs, clipped_advs, success = attack_cw(fmodel, img_tensor.detach(), label, epsilons=cw_epsilon)
    
    with torch.no_grad():
        output_adv = model(clipped_advs)
        probs_adv = torch.nn.functional.softmax(output_adv[0], dim=0)
    top_prob_adv, top_class_adv = torch.max(probs_adv, dim=0)
    adv_label = categories[top_class_adv.item()]
    adv_conf = round(top_prob_adv.item() * 100, 2)
    
    result = {
        "clean_prediction": clean_label,
        "clean_confidence": clean_conf,
        "attack": "C&W",
        "epsilon": cw_epsilon,
        "adversarial_prediction": adv_label,
        "adversarial_confidence": adv_conf,
        "attack_successful": bool(success.item()),
        "timestamp": datetime.now().isoformat()
    }
    
    log_result(result)
    
    return jsonify(result)

from autoattack import AutoAttack

@app.route('/attack/autoattack', methods=['POST'])
def autoattack_endpoint():
    file = request.files['image']
    epsilon = float(request.form.get('epsilon', 0.03))
    
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class = torch.max(probs, dim=0)
    clean_label = categories[top_class.item()]
    clean_conf = round(top_prob.item() * 100, 2)
    
    label = torch.tensor([top_class.item()]).to(device)
    adversary = AutoAttack(model, norm='Linf', eps=epsilon, version='standard', device=device)
    x_adv = adversary.run_standard_evaluation(img_tensor.detach(), label, bs=1)
    
    with torch.no_grad():
        output_adv = model(x_adv)
        probs_adv = torch.nn.functional.softmax(output_adv[0], dim=0)
    top_prob_adv, top_class_adv = torch.max(probs_adv, dim=0)
    adv_label = categories[top_class_adv.item()]
    adv_conf = round(top_prob_adv.item() * 100, 2)
    
    result = {
        "clean_prediction": clean_label,
        "clean_confidence": clean_conf,
        "attack": "AutoAttack",
        "epsilon": epsilon,
        "adversarial_prediction": adv_label,
        "adversarial_confidence": adv_conf,
        "attack_successful": clean_label != adv_label,
        "timestamp": datetime.now().isoformat()
    }
    
    log_result(result)
    
    return jsonify(result)
import torch.nn.functional as F
from collections import Counter


def denoise_defense(image, kernel_size=3):
    image = image.to(device)
    padded = F.pad(image, (1,1,1,1), mode='reflect')
    denoised = F.avg_pool2d(padded, kernel_size=kernel_size, stride=1)
    return denoised


def randomized_smoothing_predict(model, image, num_samples=50, sigma=0.35):
    model.eval()
    image = image.to(device)
    predictions = []
    with torch.no_grad():
        for _ in range(num_samples):
            noise = torch.randn_like(image) * sigma
            noisy_image = image + noise
            output = model(noisy_image)
            pred_class = torch.argmax(output, dim=1).item()
            predictions.append(pred_class)
    vote_counts = Counter(predictions)
    final_class = vote_counts.most_common(1)[0][0]
    confidence = vote_counts[final_class] / num_samples
    return final_class, confidence

def run_attack(attack_type, img_tensor, label, epsilon):
    if attack_type == "FGSM":
        img_t = img_tensor.clone().detach().to(device)
        img_t.requires_grad = True
        output = model(img_t)
        loss = nn.functional.cross_entropy(output, label)
        model.zero_grad()
        loss.backward()
        attacked = img_t + epsilon * img_t.grad.data.sign()
        attacked = torch.clamp(attacked, -3, 3)
    elif attack_type == "DeepFool":
        attack_deepfool = fb.attacks.LinfDeepFoolAttack(steps=50)
        _, attacked, _ = attack_deepfool(fmodel, img_tensor.detach(), label, epsilons=epsilon)
    elif attack_type == "C&W":
        attack_cw = fb.attacks.L2CarliniWagnerAttack(steps=100)
        _, attacked, _ = attack_cw(fmodel, img_tensor.detach(), label, epsilons=max(epsilon, 0.5))
    elif attack_type == "AutoAttack":
        adversary = AutoAttack(model, norm='Linf', eps=epsilon, version='standard', device=device)
        attacked = adversary.run_standard_evaluation(img_tensor.detach(), label, bs=1)
    else:
        attacked = pgd_attack(model, img_tensor.detach(), label, epsilon=epsilon, alpha=0.005, num_steps=20)
    
    with torch.no_grad():
        output_a = model(attacked)
        probs_a = torch.nn.functional.softmax(output_a[0], dim=0)
    top_prob_a, top_class_a = torch.max(probs_a, dim=0)
    label_a = categories[top_class_a.item()]
    conf_a = round(top_prob_a.item()*100, 2)
    
    return attacked, label_a, conf_a
@app.route('/defend/denoise', methods=['POST'])
def denoise_endpoint():
    file = request.files['image']
    epsilon = float(request.form.get('epsilon', 0.03))
    attack_type = request.form.get('attack_type', 'PGD')
    
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class = torch.max(probs, dim=0)
    clean_label = categories[top_class.item()]
    
    label = torch.tensor([top_class.item()]).to(device)
    attacked_image, attack_label, attack_conf = run_attack(attack_type, img_tensor, label, epsilon)
    
    defended_image = denoise_defense(attacked_image)
    with torch.no_grad():
        output_def = model(defended_image)
        probs_def = torch.nn.functional.softmax(output_def[0], dim=0)
    top_prob_def, top_class_def = torch.max(probs_def, dim=0)
    defended_label = categories[top_class_def.item()]
    
    result = {
        "clean_prediction": clean_label,
        "attack_used": attack_type,
        "pgd_attack_prediction": attack_label,
        "pgd_attack_confidence": attack_conf,
        "denoised_prediction": defended_label,
        "denoised_confidence": round(top_prob_def.item()*100, 2),
        "defense_recovered": defended_label == clean_label,
        "defense": "Input Denoising",
        "timestamp": datetime.now().isoformat()
    }
    
    log_result(result)
    
    return jsonify(result)


@app.route('/defend/smoothing', methods=['POST'])
def smoothing_endpoint():
    file = request.files['image']
    epsilon = float(request.form.get('epsilon', 0.03))
    sigma = float(request.form.get('sigma', 0.35))
    attack_type = request.form.get('attack_type', 'PGD')
    
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class = torch.max(probs, dim=0)
    clean_label = categories[top_class.item()]
    
    label = torch.tensor([top_class.item()]).to(device)
    attacked_image, attack_label, attack_conf = run_attack(attack_type, img_tensor, label, epsilon)
    
    smooth_class, smooth_conf = randomized_smoothing_predict(model, attacked_image, num_samples=50, sigma=sigma)
    smooth_label = categories[smooth_class]
    
    result = {
        "clean_prediction": clean_label,
        "attack_used": attack_type,
        "pgd_attack_prediction": attack_label,
        "pgd_attack_confidence": attack_conf,
        "smoothed_prediction": smooth_label,
        "smoothed_vote_confidence": round(smooth_conf*100, 2),
        "defense_recovered": smooth_label == clean_label,
        "defense": "Randomized Smoothing",
        "sigma": sigma,
        "timestamp": datetime.now().isoformat()
    }
    
    log_result(result)
    
    return jsonify(result)
import os

# Load the pre-trained adversarially-trained model (if it exists)
defended_model = models.resnet18(weights=None)  # architecture only, no pretrained weights yet
defended_model.eval()

defended_model_path = BASE_DIR / "defended_model.pth"
if defended_model_path.exists():
    defended_model.load_state_dict(torch.load(defended_model_path, map_location=device))
    defended_model = defended_model.to(device)
    defended_model.eval()
    print("Defended model loaded successfully!")
else:
    print("WARNING: defended_model.pth not found - adversarial training endpoint won't work")


@app.route('/defend/adversarial_training', methods=['POST'])
def adversarial_training_endpoint():
    file = request.files['image']
    epsilon = float(request.form.get('epsilon', 0.03))
    attack_type = request.form.get('attack_type', 'PGD')
    
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class = torch.max(probs, dim=0)
    clean_label = categories[top_class.item()]
    
    label = torch.tensor([top_class.item()]).to(device)
    attacked_image, attack_label, attack_conf = run_attack(attack_type, img_tensor, label, epsilon)
    
    with torch.no_grad():
        output_defended = defended_model(attacked_image)
        probs_defended = torch.nn.functional.softmax(output_defended[0], dim=0)
    top_prob_defended, top_class_defended = torch.max(probs_defended, dim=0)
    defended_label = categories[top_class_defended.item()]
    
    result = {
        "clean_prediction": clean_label,
        "attack_used": attack_type,
        "pgd_attack_prediction": attack_label,
        "pgd_attack_confidence": attack_conf,
        "defended_model_prediction": defended_label,
        "defended_model_confidence": round(top_prob_defended.item()*100, 2),
        "defense_recovered": defended_label == clean_label,
        "defense": "Adversarial Training",
        "timestamp": datetime.now().isoformat()
    }
    
    log_result(result)
    
    return jsonify(result)


from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


def generate_gradcam_base64(img_tensor, target_class, rgb_img):
    """Generate a Grad-CAM heatmap overlay and return it as a base64-encoded PNG."""
    target_layers = [model.layer4[-1]]
    with GradCAM(model=model, target_layers=target_layers) as cam:
        targets = [ClassifierOutputTarget(target_class)]
        grayscale_cam = cam(input_tensor=img_tensor, targets=targets)[0, :]
    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    pil_img = Image.fromarray(visualization)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@app.route('/explain/gradcam', methods=['POST'])
def gradcam_endpoint():
    file = request.files['image']
    epsilon = float(request.form.get('epsilon', 0.03))
    
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0).to(device)
    
    # Prepare the 0-1 normalized RGB numpy array for show_cam_on_image
    rgb_img = np.array(img.resize((224, 224))).astype(np.float32) / 255.0
    
    # Clean prediction
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class = torch.max(probs, dim=0)
    clean_label = categories[top_class.item()]
    clean_conf = round(top_prob.item() * 100, 2)
    clean_class_idx = top_class.item()
    
    # PGD adversarial image
    label = torch.tensor([clean_class_idx]).to(device)
    adv_image = pgd_attack(model, img_tensor.detach(), label, epsilon=epsilon, alpha=0.005, num_steps=20)
    
    # Adversarial prediction
    with torch.no_grad():
        output_adv = model(adv_image)
        probs_adv = torch.nn.functional.softmax(output_adv[0], dim=0)
    top_prob_adv, top_class_adv = torch.max(probs_adv, dim=0)
    adv_label = categories[top_class_adv.item()]
    adv_conf = round(top_prob_adv.item() * 100, 2)
    adv_class_idx = top_class_adv.item()
    
    # Generate Grad-CAM heatmaps
    clean_cam_b64 = generate_gradcam_base64(img_tensor, clean_class_idx, rgb_img)
    adv_cam_b64 = generate_gradcam_base64(adv_image, adv_class_idx, rgb_img)
    
    return jsonify({
        "clean_prediction": clean_label,
        "clean_confidence": clean_conf,
        "adversarial_prediction": adv_label,
        "adversarial_confidence": adv_conf,
        "clean_gradcam": clean_cam_b64,
        "adversarial_gradcam": adv_cam_b64
    })


@app.route('/results/recent', methods=['GET'])
def recent_results():
    if results_collection is not None:
        try:
            results = list(results_collection.find().sort("timestamp", -1).limit(5))
        except Exception as exc:
            print(f"MongoDB recent-results lookup failed; using memory fallback. {exc}")
            results = list(reversed(results_store))[:5]
    else:
        results = list(reversed(results_store))[:5]
    for r in results:
        r.pop("_id", None)
    return jsonify(results)



# ---------------------------------------------------------------------------
# Real-time defensive network monitoring module
# ---------------------------------------------------------------------------
from realtime_detector import RealtimeDetector

realtime_detector = RealtimeDetector()

@app.route('/realtime/status', methods=['GET'])
def realtime_status():
    return jsonify(realtime_detector.snapshot())

@app.route('/realtime/interfaces', methods=['GET'])
def realtime_interfaces():
    return jsonify({'interfaces': realtime_detector.interfaces(), 'available': realtime_detector.available()})

@app.route('/realtime/start', methods=['POST'])
def realtime_start():
    payload = request.get_json(silent=True) or {}
    ok, message = realtime_detector.start(payload.get('interface') or None)
    return jsonify({'ok': ok, 'message': message, 'status': realtime_detector.snapshot()}), (200 if ok else 503)

@app.route('/realtime/stop', methods=['POST'])
def realtime_stop():
    realtime_detector.stop()
    return jsonify({'ok': True, 'message': 'Real-time detector stopped.', 'status': realtime_detector.snapshot()})

if __name__ == '__main__':
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() in {"1", "true", "yes"}
    app.run(host=host, port=port, debug=debug)