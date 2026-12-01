"""Single machine mode: one kind of model on the GPU at a time (see ``coordinator``)."""

from ouranos_ml.shared.single_machine.coordinator import exclusive, exclusive_stream
from ouranos_ml.shared.single_machine.workload_lock import Workload

__all__ = ["Workload", "exclusive", "exclusive_stream"]
