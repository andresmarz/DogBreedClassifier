import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image

# 🔹 Dispositivo (CPU o GPU si tienes CUDA)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {device}")

# 🔹 Cargar modelo pre-entrenado ResNet18
model = models.resnet18(pretrained=True)
model = model.to(device)
model.eval()

# 🔹 Transformaciones (lo que la red espera)
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 🔹 Abrir imagen
img = Image.open("example.jpg").convert("RGB")
img_t = transform(img).unsqueeze(0).to(device)

# 🔹 Inferencia
with torch.no_grad():
    outputs = model(img_t)
    _, predicted = outputs.max(1)

# 🔹 Clases de ImageNet
import json, urllib.request
url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
imagenet_classes = urllib.request.urlopen(url).read().decode("utf-8").split("\n")

print(f"Predicción: {imagenet_classes[predicted]}")
