"""
Trusted KG construction pipeline:
Text -> Multi-granularity OpenIE -> Multi-evidence scoring ->
Calibration -> Risk control -> Structured KG.
"""

from .config import PipelineConfig
from .pipeline import TrustedKGPipeline

__all__ = ["PipelineConfig", "TrustedKGPipeline"]
