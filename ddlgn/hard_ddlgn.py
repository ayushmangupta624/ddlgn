import torch
import torch.nn as nn
from ddlgn.model import DDLGN, DDLGNLayer

class HardDDLGNLayer(nn.Module):
    def __init__(self, gate_indices, idxs_a, idxs_b):
        super().__init__()
        # gate_indices: [n_neurons] tensor of ints in [0, 15], one hard gate per neuron
        self.register_buffer("gate_indices", gate_indices)
        self.register_buffer("idxs_a", idxs_a)
        self.register_buffer("idxs_b", idxs_b)

    def forward(self, z):
        a = z[:, self.idxs_a]
        b = z[:, self.idxs_b]
        out = torch.zeros_like(a)
        for k in range(16):
            mask = (self.gate_indices == k)
            if mask.any():
                gate_out = DDLGNLayer.f_lookup(k, a, b)
                out[:, mask] = gate_out[:, mask]
        return out


def to_hard_network(model: DDLGN):
    hard_layers = []
    for i, layer in enumerate(model.layers):
        gate_indices = torch.argmax(layer.weights, dim=1)  # [n_neurons]
        idxs_a = getattr(model, f"idxs_a_{i}")
        idxs_b = getattr(model, f"idxs_b_{i}")
        hard_layers.append(HardDDLGNLayer(gate_indices, idxs_a, idxs_b))
    return nn.ModuleList(hard_layers)