"""
NEFTune (Noisy Embedding Fine-Tuning) Configuration
"""

import torch
import torch.nn as nn
from typing import Optional


def apply_neftune(model: nn.Module, alpha: float = 5.0) -> nn.Module:
    """
    Apply NEFTune (Noisy Embedding Fine-Tuning) to the model
    
    NEFTune adds noise to embeddings during training to improve generalization.
    
    Args:
        model: The model to apply NEFTune to
        alpha: Noise scaling factor (default: 5.0)
    
    Returns:
        Model with NEFTune applied
    """
    original_forward = None
    
    def neftune_forward(self, input_ids, *args, **kwargs):
        """Modified forward pass with noise injection"""
        embeddings = self.get_input_embeddings()(input_ids)
        
        # Add noise during training
        if self.training:
            # Generate noise
            dims = torch.tensor(embeddings.shape[1] * embeddings.shape[2])
            mag_norm = alpha / torch.sqrt(dims)
            noise = torch.zeros_like(embeddings).uniform_(-mag_norm, mag_norm)
            embeddings = embeddings + noise
        
        return embeddings
    
    # Find the embedding layer and patch it
    if hasattr(model, "get_input_embeddings"):
        embedding_layer = model.get_input_embeddings()
        if isinstance(embedding_layer, nn.Module):
            # Store original forward
            original_forward = embedding_layer.forward
            
            # Patch forward method
            embedding_layer.forward = neftune_forward.__get__(embedding_layer, type(embedding_layer))
            
            # Store reference for potential restoration
            embedding_layer._neftune_original_forward = original_forward
            embedding_layer._neftune_alpha = alpha
    
    return model


def remove_neftune(model: nn.Module) -> nn.Module:
    """Remove NEFTune from the model"""
    if hasattr(model, "get_input_embeddings"):
        embedding_layer = model.get_input_embeddings()
        if hasattr(embedding_layer, "_neftune_original_forward"):
            embedding_layer.forward = embedding_layer._neftune_original_forward
            del embedding_layer._neftune_original_forward
            del embedding_layer._neftune_alpha
    
    return model

