"""Ham predict() cua CNN theo giao dien chung cua nhom (BAN_GIAO.md)."""
from pathlib import Path

import numpy as np
import torch

from model_cnn import CNN

MAC_DINH = Path(__file__).resolve().parent.parent / "model_da_train" / "cnn.pt"
_model = None


def nap(duong_dan=MAC_DINH):
    global _model
    m = CNN()
    m.load_state_dict(torch.load(duong_dan, map_location="cpu", weights_only=True))
    m.eval()
    _model = m


def predict(anh):
    """anh: (192, 320, 2) gia tri 0-1. Tra ve (x, y, do_tin_cay), x y la pixel tren anh da cat.

    CNN hoi quy khong co do tin cay nen luon tra ve 1.0.
    """
    if _model is None:
        nap()
    vao = torch.from_numpy(np.ascontiguousarray(anh, np.float32).transpose(2, 0, 1).copy())[None]
    with torch.no_grad():
        p = _model(vao)[0] * torch.tensor([320.0, 192.0])
        q = _model(vao.flip(-1))[0] * torch.tensor([320.0, 192.0])     # anh lat ngang (nhu luc cham)
    x = (p[0].item() + 319 - q[0].item()) / 2
    y = (p[1].item() + q[1].item()) / 2
    return x, y, 1.0
