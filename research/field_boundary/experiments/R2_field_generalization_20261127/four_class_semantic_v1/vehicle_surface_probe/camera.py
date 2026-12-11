"""Current RGB frozen DINOv2-S/14 patch grid on the original paper canvas."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / "camera_cache"
ORIGINAL_WIDTH, ORIGINAL_HEIGHT = 1624, 1240
CANVAS_WIDTH, CANVAS_HEIGHT = 416, 320
CONTENT_HEIGHT, TOP = 318, 1
INPUT_SIZE, PATCH = 518, 14
RESIZED_HEIGHT = round(INPUT_SIZE * ORIGINAL_HEIGHT / ORIGINAL_WIDTH)
DINO_TOP = (INPUT_SIZE - RESIZED_HEIGHT) // 2
GRID = INPUT_SIZE // PATCH


def load_grid(sid):
    """Load an audited train or south-validation current frame as a read-only mmap."""
    if not isinstance(sid,str) or Path(sid).name != sid:
        raise ValueError(f"Invalid sample ID: {sid}")
    features = np.load(CACHE / (sid + ".npy"), mmap_mode="r", allow_pickle=False)
    if features.shape != (GRID,GRID,384) or features.dtype != np.float32:
        raise ValueError(f"Invalid DINO token grid: {sid}")
    return features


def token_xy(flat_pixels):
    """Map paper canvas pixel centers to continuous DINO patch indices (x, y)."""
    p = np.asarray(flat_pixels)
    if not np.issubdtype(p.dtype, np.integer):
        raise ValueError("flat_pixels must contain integer canvas indices")
    y, x = np.divmod(p.astype(np.int64),CANVAS_WIDTH)
    if np.any((y < TOP) | (y >= TOP+CONTENT_HEIGHT)):
        raise ValueError("Camera samples must lie inside the 416 x 318 image content")
    x_token = (x + .5) * (INPUT_SIZE / CANVAS_WIDTH) / PATCH - .5
    y_token = (DINO_TOP + (y-TOP+.5) * (RESIZED_HEIGHT / CONTENT_HEIGHT)) / PATCH - .5
    return np.stack((x_token,y_token),axis=-1).astype(np.float32)


def sample_grid(grid, flat_pixels):
    """Bilinear samples with border replication; output shape is (*indices.shape, 384)."""
    if grid.shape != (GRID,GRID,384) or grid.dtype != np.float32:
        raise ValueError("Expected 37 x 37 x 384 float32 grid")
    xy = token_xy(flat_pixels)
    coords = xy.reshape(-1,2)
    out = np.empty((len(coords),384),np.float32)
    for start in range(0,len(coords),4096):
        a = np.clip(coords[start:start+4096],0,GRID-1)
        x0,y0 = np.floor(a).astype(np.intp).T
        x1,y1 = np.minimum(x0+1,GRID-1),np.minimum(y0+1,GRID-1)
        dx,dy = (a - np.stack((x0,y0),axis=1)).astype(np.float32).T[:,:,None]
        top = grid[y0,x0] + dx * (grid[y0,x1] - grid[y0,x0])
        bottom = grid[y1,x0] + dx * (grid[y1,x1] - grid[y1,x0])
        out[start:start+len(a)] = top + dy * (bottom-top)
    return out.reshape((*xy.shape[:-1],384))
