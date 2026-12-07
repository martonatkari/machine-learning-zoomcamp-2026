from io import BytesIO
from urllib import request

import numpy as np
import onnxruntime as ort
from PIL import Image

SAMPLE_URL = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"

def download_image(url):
    with request.urlopen(url, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")

def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return np.transpose(array, (2, 0, 1))[None, ...]

tensor = prepare_image(download_image(SAMPLE_URL))
print("Q3:", round(float(tensor[0, 0, 0, 0]), 3))

session = ort.InferenceSession("hair_classifier_v1.onnx", providers=["CPUExecutionProvider"])
output = session.run(["output"], {"input": tensor})[0]
print("Q4:", round(float(output.squeeze()), 3))