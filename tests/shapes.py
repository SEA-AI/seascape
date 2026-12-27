"""What tests of grown geometry read off its faces."""

import cv2
import numpy as np

from seascape.physics.buildings import Faces


def polygons(faces: Faces) -> list[np.ndarray]:
    return np.split(np.array(faces.corners), np.cumsum(faces.sizes)[:-1])


def shared(faces: Faces) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pairs of faces in one plane that overlap: Cycles draws them black there."""
    planes: dict[tuple[float, ...], list[np.ndarray]] = {}
    for face in polygons(faces):
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        normal /= np.linalg.norm(normal)
        key = (*np.round(normal, 3) + 0.0, round(float(normal @ face[0]), 3))
        planes.setdefault(key, []).append(face)
    found = []
    for (*normal, _), sheets in planes.items():
        flat = [i for i in range(3) if i != np.argmax(np.abs(normal))]
        plans = [sheet[:, flat].astype(np.float32) for sheet in sheets]
        found += [
            (sheets[i], sheets[k])
            for i in range(len(plans))
            for k in range(i)
            if cv2.intersectConvexConvex(plans[i], plans[k])[0] > 1e-3
        ]
    return found
