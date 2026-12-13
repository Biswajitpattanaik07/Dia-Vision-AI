import os
import numpy as np
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

class TFLiteModel:
    def __init__(self, path):
        self.it = Interpreter(model_path=path, num_threads=1)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]["index"]
        outs = self.it.get_output_details()
        self.pred = next(o for o in outs if len(o["shape"]) == 2)
        self.feat = next(o for o in outs if len(o["shape"]) == 4)
        self.input_shape = tuple(self.it.get_input_details()[0]["shape"])
        self.output_shape = tuple(self.pred["shape"])
        w = os.path.join(os.path.dirname(path), "cam_weights.npy")
        self.weights = np.load(w) if os.path.exists(w) else None

    def _run(self, x):
        self.it.set_tensor(self.inp, x.astype("float32"))
        self.it.invoke()

    def predict(self, batch, **kwargs):
        out = []
        for x in batch:
            self._run(x[None])
            out.append(self.it.get_tensor(self.pred["index"])[0])
        return np.stack(out)

    def heatmap(self, x, class_idx):
        self._run(x)
        f = self.it.get_tensor(self.feat["index"])[0]
        cam = f @ self.weights[:, class_idx] if self.weights is not None else f.mean(axis=-1)
        cam = np.maximum(cam, 0)
        cam[0, :] = cam[-1, :] = 0
        cam[:, 0] = cam[:, -1] = 0
        return cam / (cam.max() + 1e-8)