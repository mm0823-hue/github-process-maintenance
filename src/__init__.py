"""Core algorithms for the Speech Mirror project.

The package intentionally keeps all inference local and uses classical image
processing, HOG/LBP features, SVM/SVR-style regressors, and dlib's HOG face
detector plus regression-tree landmark predictor.
"""

from .constants import EMOTION_CLASSES, LABEL_TO_EMOTION

__all__ = ["EMOTION_CLASSES", "LABEL_TO_EMOTION"]
