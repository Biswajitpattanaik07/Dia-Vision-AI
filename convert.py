import os, glob
import numpy as np
import tensorflow as tf
from PIL import Image

model = tf.keras.models.load_model("models/best_model.keras", compile=False)
conv = next(l for l in reversed(model.layers) if len(l.output.shape) == 4)
both = tf.keras.Model(model.inputs, [model.output, conv.output])
both.export("tmp_saved")

c = tf.lite.TFLiteConverter.from_saved_model("tmp_saved")
c.optimizations = [tf.lite.Optimize.DEFAULT]
open("models/model.tflite", "wb").write(c.convert())

# class-specific heatmap is possible if the head is pooling -> (dropout) -> dense
head = [l for l in model.layers if type(l).__name__ != "Dropout"]
simple = (type(head[-1]).__name__ == "Dense"
          and type(head[-2]).__name__ == "GlobalAveragePooling2D")
if simple:
    np.save("models/cam_weights.npy", head[-1].get_weights()[0])
print("Class-specific heatmap:", simple)

from tflite_model import TFLiteModel
small = TFLiteModel("models/model.tflite")
h, w = small.input_shape[1:3]
for p in glob.glob("uploads/*"):
    name = os.path.basename(p)
    if name.startswith(("gradcam_", "heat_")) or not p.lower().endswith((".png", ".jpg", ".jpeg")):
        continue
    x = np.array(Image.open(p).convert("RGB").resize((w, h)), "float32")[None]
    print(name, "\n  old", model.predict(x, verbose=0)[0].round(3),
          "\n  new", small.predict(x)[0].round(3))