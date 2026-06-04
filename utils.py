import numpy as np
import cv2
from scipy.fft import fft2

def extract_features(image):
    """
    Extract 50 features for deepfake detection
    """
    features = []
    
    # Ensure image is RGB
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Resize to 128x128
    if image.shape[0] != 128 or image.shape[1] != 128:
        image = cv2.resize(image, (128, 128))
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # 1. Edge features (5 features)
    edges = cv2.Canny(gray, 100, 200)
    features.append(np.mean(edges) / 255)
    features.append(np.std(edges) / 255)
    features.append(np.max(edges) / 255)
    features.append(np.min(edges) / 255)
    features.append(np.percentile(edges, 75) / 255)
    
    # 2. Color features (9 features - 3 channels * 3 stats)
    for channel in range(3):
        features.append(np.mean(image[:, :, channel]) / 255)
        features.append(np.std(image[:, :, channel]) / 255)
        features.append(np.var(image[:, :, channel]) / 255)
    
    # 3. Frequency features (5 features)
    fft = np.abs(fft2(gray))
    h, w = fft.shape
    features.append(np.mean(fft[:h//2, :w//2]) / 1000)  # Low freq
    features.append(np.mean(fft[h//2:, w//2:]) / 1000)  # High freq
    features.append(np.mean(fft) / 1000)
    features.append(np.std(fft) / 1000)
    features.append(np.max(fft) / 1000)
    
    # 4. Texture features (5 features)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    features.append(np.mean(np.abs(laplacian)) / 100)
    features.append(np.std(laplacian) / 100)
    features.append(np.max(np.abs(laplacian)) / 100)
    features.append(np.percentile(np.abs(laplacian), 75) / 100)
    features.append(np.percentile(np.abs(laplacian), 25) / 100)
    
    # 5. Statistical features (8 features)
    features.append(np.mean(gray) / 255)
    features.append(np.std(gray) / 255)
    features.append(np.median(gray) / 255)
    features.append(np.max(gray) / 255)
    features.append(np.min(gray) / 255)
    features.append(np.percentile(gray, 25) / 255)
    features.append(np.percentile(gray, 75) / 255)
    features.append((np.percentile(gray, 75) - np.percentile(gray, 25)) / 255)
    
    # 6. Noise features (3 features)
    noise = gray - cv2.GaussianBlur(gray, (5, 5), 0)
    features.append(np.mean(np.abs(noise)) / 255)
    features.append(np.std(noise) / 255)
    features.append(np.max(np.abs(noise)) / 255)
    
    # 7. Face detection (1 feature)
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        features.append(len(faces))
    except:
        features.append(0)
    
    # 8. Additional features to reach 50
    # Histogram features (4 features)
    hist = np.histogram(gray, bins=4, density=True)[0]
    features.extend(hist)
    
    # Moment features (2 features)
    moments = cv2.moments(gray)
    features.append(moments.get('mu02', 0) / 1000000)
    features.append(moments.get('mu20', 0) / 1000000)
    
    # Make sure we have exactly 50 features
    if len(features) < 50:
        features.extend([0] * (50 - len(features)))
    elif len(features) > 50:
        features = features[:50]
    
    return np.array(features)