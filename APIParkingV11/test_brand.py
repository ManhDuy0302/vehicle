import torch
from torchvision import transforms
from PIL import Image
import time
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

checkpoint = torch.load('D:/FPT/vehicle/APIParkingV11/resources/weight/efficientnet_b1_brand_FPT_180126.pt', map_location=device, weights_only=False)
model = checkpoint['model']
model.eval()

CLASS_NAMES = checkpoint['class_names']
transform_info = checkpoint['transform_info']

transform = transforms.Compose([
    transforms.Resize(transform_info['image_size']),
    transforms.ToTensor(),
    transforms.Normalize(transform_info['normalize_mean'], transform_info['normalize_std'])
])

print(f"Model loaded for {len(CLASS_NAMES)} classes")

while True:
    path = input("Image path: ").strip()
    if path.lower() in ['quit', 'exit', 'q']:
        break

    if not os.path.exists(path):
        print("File not found")
        continue

    image = Image.open(path).convert('RGB')
    tensor = transform(image).unsqueeze(0).to(device)

    start_time = time.time()
    with torch.no_grad():
        output = model(tensor)
        prob = torch.softmax(output, dim=1)
        conf, pred = torch.max(prob, 1)
    infer_time = (time.time() - start_time) * 1000

    print(f"{CLASS_NAMES[pred.item()]} - {conf.item():.2%} - {infer_time:.1f}ms")
