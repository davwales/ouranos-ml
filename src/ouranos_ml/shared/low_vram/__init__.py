"""Low VRAM mode: one kind of model on the GPU at a time (see ``coordinator``)."""

from ouranos_ml.shared.low_vram.coordinator import exclusive, exclusive_stream
from ouranos_ml.shared.low_vram.workload_lock import Workload

__all__ = ["Workload", "exclusive", "exclusive_stream"]
