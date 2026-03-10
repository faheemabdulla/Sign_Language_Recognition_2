import numpy as np

def normalize_landmarks(landmarks):
    """
    Normalizes 21 hand landmarks to be rotation-invariant, scale-invariant,
    and position-invariant.

    Steps:
      1. Translate so the wrist (landmark 0) is the origin.
      2. Rotate so the wrist→middle-finger-MCP (landmark 9) axis points straight up.
      3. Scale by the wrist-to-middle-finger distance so hand size does not matter.

    Args:
        landmarks: flat list of 42 floats [x0,y0, x1,y1, ...]
    Returns:
        list of 42 normalised floats
    """
    lm = np.array(landmarks, dtype=np.float32).reshape(21, 2)

    # 1. Translate: wrist to origin
    lm = lm - lm[0]

    # 2. Rotate: align wrist→middle-MCP vector to point straight up (0, -1)
    ref = lm[9]                          # middle-finger MCP
    angle = np.arctan2(ref[0], -ref[1])  # angle to rotate to vertical
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rot = np.array([[cos_a, -sin_a],
                    [sin_a,  cos_a]])
    lm = lm @ rot.T

    # 3. Scale: divide by wrist-to-middle-MCP distance
    scale = np.linalg.norm(lm[9])
    if scale > 1e-6:
        lm = lm / scale

    return lm.flatten().tolist()
