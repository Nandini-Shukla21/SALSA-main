"""Modern SALSA architecture entry point.

The training code keeps importing `src.model.TransformerModel` for backward
compatibility. This module provides the explicit modernized model path for new
research code and papers.
"""

from src.model.transformer import TransformerModel as ModernSALSAModel


__all__ = ["ModernSALSAModel"]
