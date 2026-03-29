"""
Dashboard Server — Serve HTML dashboard + handle predictions.
Usage: python server.py
Open: http://localhost:8080
"""

import sys, os, io, json, base64, cv2, torch, warnings, re
import numpy as np
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse

warnings.filterwarnings('ignore')
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'

PROJECT_ROOT = r'd:\KLS_02\Method2_Effb5'
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from src.models import build_model
from src.preprocessing import improved_preprocess
from src.augmentation import get_val_transforms, get_tta_transforms

# ============================================================
# LOAD MODEL
# ============================================================
IMG_SIZE = 384
CLASS_NAMES = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']
MODEL_PATH = os.path.join(PROJECT_ROOT, 'best_improved_efficientnetb5.pth')

if torch.xpu.is_available():
    device = torch.device('xpu')
elif torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

print(f'Device: {device}')
print(f'Loading model...')
model = build_model(model_name='efficientnet_b5', num_classes=5, pretrained=False)
state_dict = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
model.load_state_dict(state_dict)
del state_dict
model = model.to(device)
model.eval()
print('Model ready!')


def predict_image(img_bytes, use_tta=True):
    """Predict from raw image bytes."""
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_processed = improved_preprocess(img_rgb, IMG_SIZE)

    model.eval()
    with torch.no_grad():
        if use_tta:
            transforms = get_tta_transforms(IMG_SIZE)
            all_probs = []
            for t in transforms:
                aug = t(image=img_processed)
                tensor = aug['image'].unsqueeze(0).to(device)
                out = model(tensor)
                probs = torch.softmax(out.float(), dim=1).cpu().numpy()[0]
                all_probs.append(probs)
                del tensor, out
            probs = np.mean(all_probs, axis=0)
        else:
            t = get_val_transforms(IMG_SIZE)
            aug = t(image=img_processed)
            tensor = aug['image'].unsqueeze(0).to(device)
            out = model(tensor)
            probs = torch.softmax(out.float(), dim=1).cpu().numpy()[0]
            del tensor, out

    if device.type == 'xpu':
        torch.xpu.empty_cache()

    pred = int(np.argmax(probs))
    return {
        'class': pred,
        'label': CLASS_NAMES[pred],
        'confidence': float(probs[pred]),
        'probabilities': {CLASS_NAMES[i]: float(probs[i]) for i in range(5)},
    }


class DashboardHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == '/' or parsed.path == '/dashboard.html':
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            with open(os.path.join(PROJECT_ROOT, 'dashboard.html'), 'rb') as f:
                self.wfile.write(f.read())

        elif parsed.path == '/api/history':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            history_path = os.path.join(PROJECT_ROOT, 'training_history_resume.json')
            if os.path.exists(history_path):
                with open(history_path, 'r') as f:
                    data = json.load(f)
            else:
                data = None
            self.wfile.write(json.dumps(data).encode())

        elif parsed.path == '/api/metrics':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            metrics_path = os.path.join(PROJECT_ROOT, 'evaluation_metrics.json')
            if os.path.exists(metrics_path):
                with open(metrics_path, 'r') as f:
                    data = json.load(f)
            else:
                data = None
            self.wfile.write(json.dumps(data).encode())

        elif parsed.path.endswith(('.png', '.jpg', '.jpeg', '.ico')):
            filepath = os.path.join(PROJECT_ROOT, parsed.path.lstrip('/'))
            if os.path.exists(filepath):
                self.send_response(200)
                ext = parsed.path.rsplit('.', 1)[-1]
                mime = {'png': 'image/png', 'jpg': 'image/jpeg', 'jpeg': 'image/jpeg', 'ico': 'image/x-icon'}
                self.send_header('Content-type', mime.get(ext, 'application/octet-stream'))
                self.end_headers()
                with open(filepath, 'rb') as f:
                    self.wfile.write(f.read())
            else:
                self.send_response(404)
                self.end_headers()

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == '/api/predict':
            content_type = self.headers.get('Content-Type', '')
            length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(length)

            img_bytes = None
            use_tta = True

            if 'multipart/form-data' in content_type:
                # Parse boundary from content-type
                boundary = re.search(r'boundary=(.+)', content_type)
                if boundary:
                    boundary = boundary.group(1).encode()
                    parts = body.split(b'--' + boundary)
                    for part in parts:
                        if b'name="image"' in part:
                            # Extract file data after \r\n\r\n
                            idx = part.find(b'\r\n\r\n')
                            if idx != -1:
                                img_bytes = part[idx+4:]
                                # Remove trailing \r\n
                                if img_bytes.endswith(b'\r\n'):
                                    img_bytes = img_bytes[:-2]
                        elif b'name="tta"' in part:
                            idx = part.find(b'\r\n\r\n')
                            if idx != -1:
                                val = part[idx+4:].strip()
                                use_tta = val == b'true'
            else:
                img_bytes = body

            result = predict_image(img_bytes, use_tta=use_tta) if img_bytes else None

            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()

            if result:
                self.wfile.write(json.dumps(result).encode())
            else:
                self.wfile.write(json.dumps({'error': 'Cannot read image'}).encode())

    def log_message(self, format, *args):
        pass  # Suppress access logs


if __name__ == '__main__':
    port = 8080
    server = HTTPServer(('localhost', port), DashboardHandler)
    print(f'\nDashboard: http://localhost:{port}')
    print('Press Ctrl+C to stop.\n')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nServer stopped.')
        server.server_close()
