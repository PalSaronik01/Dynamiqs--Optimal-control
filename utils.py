import numpy as np

def clip_pulses(x, limit=6.0):
    """Clip amplitude to a safe bound."""
    return np.clip(x, -limit, limit)

def to_numpy(x):
    """Convert JAX Array to NumPy array safely."""
    return np.array(x)

def pack_submission(mem_x, mem_y, qu_x, qu_y):
    """Pack pulses into submission dict."""
    return {
        "memory": {
            "x": mem_x.tolist(),
            "y": mem_y.tolist()
        },
        "qubit": {
            "x": qu_x.tolist(),
            "y": qu_y.tolist()
        }
    }
