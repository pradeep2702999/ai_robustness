import urllib.request
import os

MODEL_URL = (
    "https://github.com/opencv/opencv_contrib/"
    "raw/4.x/modules/dnn_superres/samples/EDSR_x2.pb"
)

MODEL_PATH = "EDSR_x2.pb"

if not os.path.exists(MODEL_PATH):
    print("Downloading EDSR_x2.pb...")
    urllib.request.urlretrieve(
        MODEL_URL,
        MODEL_PATH
    )
    print("EDSR_x2.pb downloaded.")