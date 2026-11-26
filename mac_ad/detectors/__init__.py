from .base import DetectorConfig, ReconstructionDetector
from .mac import MAC, MACConfig
from .masked_ae import MaskedAE, MaskedAEConfig

DETECTORS = {MAC.name: MAC, MaskedAE.name: MaskedAE}


def get_detector(name: str):
    try:
        return DETECTORS[name]
    except KeyError:
        raise KeyError(f"Unknown detector {name!r}; choose from {sorted(DETECTORS)}") from None


__all__ = ["DETECTORS", "DetectorConfig", "MAC", "MACConfig", "MaskedAE", "MaskedAEConfig", "ReconstructionDetector", "get_detector"]
