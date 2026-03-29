"""
Improved Preprocessing for Diabetic Retinopathy.
Pipeline: Circle Crop → Auto Brightness → Bilateral Denoising
        → Green Channel CLAHE → Gaussian Blur Sub → Resize 384
"""

import cv2
import numpy as np


def circle_crop(img):
    """
    Cải tiến 1: Circle Crop
    Loại bỏ viền đen xung quanh ảnh fundus, giữ vùng tròn võng mạc.
    """
    h, w = img.shape[:2]

    # Tìm vùng sáng (không phải viền đen)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Threshold thấp để bắt được cả ảnh tối
    _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)

    # Tìm contour lớn nhất
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img

    largest = max(contours, key=cv2.contourArea)
    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    cx, cy, radius = int(cx), int(cy), int(radius)

    # Nếu radius quá nhỏ (ảnh lỗi), trả về ảnh gốc
    if radius < min(h, w) * 0.2:
        return img

    # Tạo mask tròn và crop
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), radius, 255, -1)
    result = cv2.bitwise_and(img, img, mask=mask)

    # Crop bounding box
    x1 = max(0, cx - radius)
    y1 = max(0, cy - radius)
    x2 = min(w, cx + radius)
    y2 = min(h, cy + radius)

    if x2 - x1 > 10 and y2 - y1 > 10:
        result = result[y1:y2, x1:x2]

    return result


def auto_brightness(img, target_brightness=128):
    """
    Cải tiến 2: Auto Brightness Normalization
    Chuẩn hóa sáng ảnh về cùng mức (ảnh APTOS chụp từ nhiều thiết bị khác nhau).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Tính brightness trung bình (chỉ tính vùng không đen)
    mask = gray > 10
    if mask.sum() == 0:
        return img
    current_brightness = gray[mask].mean()

    if current_brightness < 1:
        return img

    # Scale để đạt target brightness
    ratio = target_brightness / current_brightness
    ratio = np.clip(ratio, 0.5, 2.0)  # Giới hạn để tránh quá sáng/tối
    adjusted = cv2.convertScaleAbs(img, alpha=ratio, beta=0)
    return adjusted


def bilateral_denoise(img, d=9, sigma_color=75, sigma_space=75):
    """
    Cải tiến 3: Bilateral Denoising
    Giảm nhiễu nhưng GIỮ CẠNH tổn thương (khác Gaussian blur làm mờ cạnh).
    """
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def green_channel_clahe(img, clip_limit=2.5, tile_grid_size=(8, 8)):
    """
    Cải tiến 4: Green Channel CLAHE
    Kênh Green chứa nhiều thông tin mạch máu nhất trong ảnh fundus.
    CLAHE trên kênh G → tăng contrast cục bộ cho mạch máu và tổn thương.
    """
    b, g, r = cv2.split(img)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    g_enhanced = clahe.apply(g)
    return cv2.merge([b, g_enhanced, r])


def gaussian_blur_subtraction(img, sigma=10):
    """
    Ben Graham's method: Trừ Gaussian blur để tăng local contrast.
    Giữ nguyên từ baseline.
    """
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    result = cv2.addWeighted(img, 4, blur, -4, 128)
    return result


def improved_preprocess(img, img_size=384):
    """
    Improved Preprocessing Pipeline — 6 bước:
    1. Circle Crop — loại viền đen
    2. Auto Brightness — chuẩn hóa sáng
    3. Bilateral Denoising — khử nhiễu giữ cạnh
    4. Green Channel CLAHE — tăng contrast mạch máu
    5. Gaussian Blur Sub — tăng local contrast (Ben Graham)
    6. Resize 384×384
    """
    # Resize trước khi xử lý (tăng tốc preprocessing)
    img = cv2.resize(img, (img_size, img_size))

    img = circle_crop(img)
    img = auto_brightness(img)
    img = bilateral_denoise(img)
    img = green_channel_clahe(img)
    img = gaussian_blur_subtraction(img)

    # Resize lại sau circle crop (có thể thay đổi kích thước)
    img = cv2.resize(img, (img_size, img_size))

    return img
