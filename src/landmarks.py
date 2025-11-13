import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh

def get_face_landmarks(image_bgr, max_faces=1, refine_landmarks=False):
    """
    Detect face landmarks in an image using MediaPipe Face Mesh.
    
    Args:
        image_bgr: np.array, BGR image (as read by cv2)
        max_faces: int, maximum number of faces to detect
        refine_landmarks: bool, whether to refine iris landmarks
    
    Returns:
        List of dictionaries, each with:
        - 'landmarks': np.array of shape (468,2)
        - 'bbox': tuple (x_min, y_min, x_max, y_max)
    """
    h, w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=max_faces,
        refine_landmarks=refine_landmarks,
        min_detection_confidence=0.5
    ) as face_mesh:
        results = face_mesh.process(image_rgb)

    faces = []
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            pts = np.array([[int(lm.x * w), int(lm.y * h)] for lm in face_landmarks.landmark])
            x_min, y_min = pts[:,0].min(), pts[:,1].min()
            x_max, y_max = pts[:,0].max(), pts[:,1].max()
            faces.append({'landmarks': pts, 'bbox': (x_min, y_min, x_max, y_max)})
    return faces

def get_eye_centers(landmarks):
    """
    Compute the center points of left and right eyes from landmarks.
    
    Returns:
        left_eye: (x, y)
        right_eye: (x, y)
    """
    left_eye_idxs = [33, 133, 160, 159, 158, 157, 173]
    right_eye_idxs = [263, 362, 387, 386, 385, 384, 398]

    left_eye = landmarks[left_eye_idxs].mean(axis=0).astype(int)
    right_eye = landmarks[right_eye_idxs].mean(axis=0).astype(int)

    return tuple(left_eye), tuple(right_eye)
