"""
Predict Diabetic Retinopathy — Load model & predict without training.
Usage:
    python predict.py image.png
    python predict.py folder_of_images/
    python predict.py image1.png image2.png image3.png
"""

import sys, os, cv2, torch, warnings
import numpy as np

warnings.filterwarnings('ignore')
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'

PROJECT_ROOT = r'd:\KLS_02\Method2_Effb5'
sys.path.insert(0, PROJECT_ROOT)

from src.models import build_model
from src.preprocessing import improved_preprocess
from src.augmentation import get_val_transforms, get_tta_transforms

# ============================================================
# CONFIG
# ============================================================
MODEL_PATH = os.path.join(PROJECT_ROOT, 'best_improved_efficientnetb5.pth')
IMG_SIZE = 384
CLASS_NAMES = ['0 - No DR', '1 - Mild', '2 - Moderate', '3 - Severe', '4 - Proliferative']
USE_TTA = True  # True = accurate (5 augmentations), False = fast (1 pass)

# ============================================================
# DEVICE
# ============================================================
if torch.xpu.is_available():
    device = torch.device('xpu')
elif torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

# ============================================================
# LOAD MODEL (once)
# ============================================================
print(f'Device: {device}')
print(f'Loading model: {MODEL_PATH}')

model = build_model(model_name='efficientnet_b5', num_classes=5, pretrained=False)
state_dict = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
model.load_state_dict(state_dict)
del state_dict
model = model.to(device)
model.eval()
print('Model loaded!\n')


def preprocess_image(img_path):
    """Load and preprocess a single image."""
    img = cv2.imread(img_path)
    if img is None:
        print(f'  [ERROR] Cannot read: {img_path}')
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = improved_preprocess(img, IMG_SIZE)
    return img


def predict_single(img, transform):
    """Predict one image with one transform."""
    augmented = transform(image=img)
    tensor = augmented['image'].unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output.float(), dim=1)
    del tensor, output
    return probs.cpu().numpy()[0]


def predict(img_path):
    """Predict DR grade for a single image (with optional TTA)."""
    img = preprocess_image(img_path)
    if img is None:
        return

    if USE_TTA:
        transforms = get_tta_transforms(IMG_SIZE)
        all_probs = [predict_single(img, t) for t in transforms]
        probs = np.mean(all_probs, axis=0)
    else:
        transform = get_val_transforms(IMG_SIZE)
        probs = predict_single(img, transform)

    pred_class = np.argmax(probs)
    confidence = probs[pred_class] * 100

    filename = os.path.basename(img_path)
    print(f'{filename}:')
    print(f'  Result: {CLASS_NAMES[pred_class]} (confidence: {confidence:.1f}%)')
    print(f'  Probabilities:')
    for i, name in enumerate(CLASS_NAMES):
        bar = '#' * int(probs[i] * 30)
        print(f'    {name:<20s} {probs[i]*100:5.1f}% {bar}')
    print()

    if device.type == 'xpu':
        torch.xpu.empty_cache()

    return pred_class, probs


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage:')
        print('  python predict.py image.png')
        print('  python predict.py folder/')
        print('  python predict.py img1.png img2.png img3.png')
        print(f'\nTTA: {"ON (5 augmentations)" if USE_TTA else "OFF (fast)"}')
        sys.exit(1)

    paths = []
    for arg in sys.argv[1:]:
        if os.path.isdir(arg):
            for f in sorted(os.listdir(arg)):
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    paths.append(os.path.join(arg, f))
        elif os.path.isfile(arg):
            paths.append(arg)
        else:
            print(f'[SKIP] Not found: {arg}')

    if not paths:
        print('No images found.')
        sys.exit(1)

    print(f'Predicting {len(paths)} image(s)... (TTA: {"ON" if USE_TTA else "OFF"})\n')

    for p in paths:
        predict(p)
