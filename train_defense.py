import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.models import ResNet18_Weights
from PIL import Image
import urllib.request
import copy
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

weights = ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)
model = model.to(device)
model.eval()
categories = weights.meta["categories"]
preprocess = weights.transforms()

# Download the same training images we used in Colab
sample_urls = [
    "https://github.com/pytorch/hub/raw/master/images/dog.jpg",
    "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n01530575_brambling.JPEG",
    "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n02123045_tabby.JPEG",
    "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n02504458_African_elephant.JPEG",
    "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n02690373_airliner.JPEG",
    "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n02099712_Labrador_retriever.JPEG",
    "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n02481823_chimpanzee.JPEG",
    "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n03444034_go-kart.JPEG",
    "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n07747607_orange.JPEG",
    "https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/n02804610_bassoon.JPEG",
]

training_images = []
training_labels = []

print("Downloading training images...")
for i, url in enumerate(sample_urls):
    try:
        image_path = BASE_DIR / f"train_img_{i}.jpg"
        urllib.request.urlretrieve(url, image_path)
        im = Image.open(image_path).convert("RGB")
        tensor = preprocess(im).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(tensor)
            pred_class = torch.argmax(out, dim=1)
        training_images.append(tensor)
        training_labels.append(pred_class)
        print(f"Loaded {i+1}/10: {categories[pred_class.item()]}")
    except Exception as e:
        print(f"Skipped image {i+1}: {e}")

print(f"\nTotal images loaded: {len(training_images)}")
print("Starting adversarial training...")

defended_model = copy.deepcopy(model)
defended_model.train()
optimizer = optim.Adam(defended_model.parameters(), lr=0.0001)

num_epochs = 30
for epoch in range(num_epochs):
    epoch_loss = 0
    for img_t, lbl in zip(training_images, training_labels):
        img_clean = img_t.clone().detach().to(device)
        img_clean.requires_grad = True
        output = defended_model(img_clean)
        loss = nn.functional.cross_entropy(output, lbl)
        defended_model.zero_grad()
        loss.backward()
        adv_example = img_clean + 0.03 * img_clean.grad.data.sign()
        adv_example = torch.clamp(adv_example, -3, 3).detach()
        
        optimizer.zero_grad()
        output_clean = defended_model(img_t.clone().detach().to(device))
        output_adv = defended_model(adv_example)
        loss_clean = nn.functional.cross_entropy(output_clean, lbl)
        loss_adv = nn.functional.cross_entropy(output_adv, lbl)
        combined_loss = 0.5 * loss_clean + 0.5 * loss_adv
        combined_loss.backward()
        optimizer.step()
        epoch_loss += combined_loss.item()
    
    avg_loss = epoch_loss / len(training_images)
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}/{num_epochs}, Avg Loss: {avg_loss:.4f}")

defended_model.eval()

# Save the trained model to disk
torch.save(defended_model.state_dict(), BASE_DIR / "defended_model.pth")
print("\nDefended model saved as 'defended_model.pth'!")