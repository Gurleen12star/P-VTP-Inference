"""
Quantization wrapper for injecting P-VTP into locked 4-bit INT4/NF4 layers.
"""
import torch
import torch.nn as nn
from src.synthesizer.core import PVTPMetaSynthesizer

class PVTPQuantizedWrapper(nn.Module):
    """
    Wraps a frozen quantized layer to apply dynamic P-VTP updates 
    without requiring backward-pass graph caching.
    """
    def __init__(self, base_layer: nn.Module, synthesizer: PVTPMetaSynthesizer):
        super().__init__()
        self.base_layer = base_layer 
        self.synthesizer = synthesizer    

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Frozen base execution
        base_out = self.base_layer(x)
        
        # Enforce high-precision synthesis space
        x_cast = x.to(torch.bfloat16)
        w_a, w_b = self.synthesizer(x_cast)
        
        # Multi-tenant state isolation via batched matrix multiplication (bmm)
        delta_intermediate = torch.bmm(x_cast, w_a) 
        delta_out = torch.bmm(delta_intermediate, w_b)
        
        return base_out + delta_out.to(base_out.dtype)