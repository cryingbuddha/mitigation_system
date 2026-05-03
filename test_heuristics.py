import numpy as np
from PIL import Image
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'unified_backend')))
from models_wrapper import UnifiedModelsWrapper
import base64
import io

def img_to_b64(img):
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffered.getvalue()).decode()

wrapper = UnifiedModelsWrapper()

# 1. Create a very smooth, Gemini-like image (low noise, high saturation)
smooth = np.zeros((512, 512, 3), dtype=np.uint8)
for i in range(512):
    for j in range(512):
        smooth[i, j] = [min(255, i//2 + 50), min(255, j//2 + 50), 150]
img_smooth = Image.fromarray(smooth)
res1 = wrapper.predict_video_image(img_to_b64(img_smooth))
print("Smooth image score:", res1)

# 2. Create a noisy, real-like image
noisy = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
img_noisy = Image.fromarray(noisy)
res2 = wrapper.predict_video_image(img_to_b64(img_noisy))
print("Noisy image score:", res2)
