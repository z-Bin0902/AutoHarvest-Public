"""Inference from a current raw RGB and buffered RGB arrivals, with no other sensors or labels."""
import numpy as np
import torch

from paired_model import teacher_logits
from study import H, W, canvas, select_previous


@torch.inference_mode()
def segment(student, teacher, current_ref, current_rgb, arrivals):
    # The caller supplies one camera stream from one session. Each entry is (camera reference, RGB).
    assert student.arm == "A" and not student.training and not teacher.training
    prior = select_previous(current_ref, [ref for ref, _ in arrivals])
    if prior is None:
        logits = torch.zeros(1, 4, H//4, W//4, dtype=torch.float16, device="cuda")
    else:
        image = next(image for ref, image in arrivals if ref is prior)
        logits = teacher_logits(teacher, canvas(image)[None])
    inputs = dict(rgb=torch.from_numpy(canvas(current_rgb)[None]).cuda().float().div_(255.),
                  history_logits=logits, has_history=torch.tensor([prior is not None], device="cuda"))
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        probabilities = student(inputs).softmax(1)
    return probabilities, prior
