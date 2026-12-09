"""DeShade: lightweight GAN-based shadow and background removal.

The package is split so that the inference/web side never imports PyTorch:

* ``deshade.inference`` and ``deshade.guided_filter`` need only NumPy and
  ONNX Runtime (used by the web app and the command-line tools).
* ``deshade.models``, ``deshade.data``, ``deshade.losses`` and
  ``deshade.train_utils`` need PyTorch (used for training and evaluation).
"""

__version__ = "2.0.0"
