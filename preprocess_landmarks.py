import numpy as np

def normalize_landmarks(landmarks):
    """
    Normalizes a list of (x, y) hand landmarks to be relative to the wrist (landmark 0)
    and scaled to a consistent size.
    
    Args:
        landmarks (list or array): Flat list of 42 floats [x0, y0, x1, y1, ...]
        
    Returns:
        list: Normalized 42 floats
    """
    # 1. Convert to numpy array and reshape to (21, 2) for X, Y
    lm_array = np.array(landmarks).reshape(21, 2)
    
    # 2. Translate coordinates to make the wrist (index 0) the origin (0,0)
    wrist = lm_array[0]
    translated = lm_array - wrist
    
    # 3. Scale coordinates based on the max bounding box size to maintain aspect ratio
    max_val = np.max(np.abs(translated))
    if max_val > 0:
        normalized = translated / max_val
    else:
        normalized = translated
        
    # 4. Flatten back to 42 elements
    return normalized.flatten().tolist()
