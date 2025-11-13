import numpy as np

def classify_face_shape(landmarks):
    """
    Classify face shape based on landmarks.

    Args:
        landmarks: np.array of shape (468,2)
    
    Returns:
        str: face shape ('round', 'oval', 'square', 'heart', 'diamond', 'oblong')
    """
    if landmarks.shape[0] != 468:
        raise ValueError("Expected 468 landmarks from MediaPipe Face Mesh")

    # Width and Height of the face
    w = landmarks[:,0].max() - landmarks[:,0].min()
    h = landmarks[:,1].max() - landmarks[:,1].min()
    ratio = w / (h + 1e-6)

    # Jaw width
    left_jaw = landmarks[234][0]
    right_jaw = landmarks[454][0]
    jaw_ratio = abs(right_jaw - left_jaw) / (w + 1e-6)

    # Forehead to nose ratio
    top_y = landmarks[:,1].min()
    nose_y = landmarks[1][1]
    forehead_ratio = (nose_y - top_y) / (h + 1e-6)

    # Classification rules
    if 0.95 <= ratio <= 1.05:
        face = "round"
    elif ratio < 0.75:
        face = "oval" if jaw_ratio < 0.42 else "oblong"
    else:
        if jaw_ratio > 0.48:
            face = "square"
        else:
            face = "heart" if forehead_ratio < 0.20 else "diamond"

    return face
