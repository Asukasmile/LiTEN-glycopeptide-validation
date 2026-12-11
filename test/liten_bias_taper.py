"""Smooth the vector-message bias near the LiTEN-FF distance cutoff in memory."""

import math
from functools import partial


def _message(layer, original, start, width, node_scalar, node_vector, edge_index, dist, edge_vector, edge_feats):
    fraction = ((dist - start) / width).clamp(0., 1.)
    remove = fraction**3 * (10. - 15. * fraction + 6. * fraction**2)

    def taper(_module, _inputs, output):
        return output - remove.unsqueeze(-1) * layer.part_linear1.bias

    hook = layer.part_linear1.register_forward_hook(taper)
    try:
        return original(node_scalar, node_vector, edge_index, dist, edge_vector, edge_feats)
    finally:
        hook.remove()


def taper_message_bias(model, width):
    cutoff = float(model.cutoff)
    if not math.isfinite(width) or not 0 < width < cutoff:
        raise ValueError("Bias taper width must be between zero and the model cutoff")
    for layer in model.Interaction:
        if layer.part_linear1.bias is None or float(layer.cutoff.cutoff) != cutoff:
            raise ValueError("Unexpected vector-message bias or layer cutoff")
        layer.message = partial(_message, layer, layer.message, cutoff - width, width)
    return model
