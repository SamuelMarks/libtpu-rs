"""`libtpu.sdk` subpackage providing TPU telemetry, slice, tpuz, debug, and diagnostics APIs.

Replicates the exact submodule hierarchy of `libtpu/sdk.so` (`PyInit_sdk`) from
the official Google Cloud TPU `libtpu` wheel.
"""

from __future__ import annotations

import libtpu.sdk.slice as sdk_slice
from libtpu import (
    get_sdk_c_api_capsule as get_sdk_c_api_capsule,
)
from libtpu import (
    load_native_sdk_module as load_native_sdk_module,
)
from libtpu.sdk import (
    debug as debug,
)
from libtpu.sdk import (
    diagnostics as diagnostics,
)
from libtpu.sdk import (
    tpumonitoring as tpumonitoring,
)
from libtpu.sdk import (
    tpuz as tpuz,
)
from libtpu.sdk.tpumonitoring import (
    ChipCoordinates as ChipCoordinates,
)
from libtpu.sdk.tpumonitoring import (
    GraduationTelemetry as GraduationTelemetry,
)
from libtpu.sdk.tpumonitoring import (
    LibtpuSdkMetric as LibtpuSdkMetric,
)
from libtpu.sdk.tpumonitoring import (
    Phase5Telemetry as Phase5Telemetry,
)
from libtpu.sdk.tpumonitoring import (
    PmuTelemetrySnapshot as PmuTelemetrySnapshot,
)
from libtpu.sdk.tpumonitoring import (
    SdkClient as SdkClient,
)
from libtpu.sdk.tpumonitoring import (
    SiliconFrontierTelemetry as SiliconFrontierTelemetry,
)
from libtpu.sdk.tpumonitoring import (
    VfioBar2PinningStats as VfioBar2PinningStats,
)
from libtpu.sdk.tpumonitoring import (
    get_chip_coordinates as get_chip_coordinates,
)
from libtpu.sdk.tpumonitoring import (
    get_core_state_summary as get_core_state_summary,
)
from libtpu.sdk.tpumonitoring import (
    get_graduation_telemetry as get_graduation_telemetry,
)
from libtpu.sdk.tpumonitoring import (
    get_metric as get_metric,
)
from libtpu.sdk.tpumonitoring import (
    get_phase5_telemetry as get_phase5_telemetry,
)
from libtpu.sdk.tpumonitoring import (
    get_pmu_telemetry_snapshot as get_pmu_telemetry_snapshot,
)
from libtpu.sdk.tpumonitoring import (
    get_silicon_frontier_telemetry as get_silicon_frontier_telemetry,
)
from libtpu.sdk.tpumonitoring import (
    get_vfio_bar2_stats as get_vfio_bar2_stats,
)
from libtpu.sdk.tpumonitoring import (
    list_supported_metrics as list_supported_metrics,
)

__version__: str = "0.0.54"

__all__: list[str] = [
    "ChipCoordinates",
    "GraduationTelemetry",
    "LibtpuSdkMetric",
    "Phase5Telemetry",
    "PmuTelemetrySnapshot",
    "SdkClient",
    "SiliconFrontierTelemetry",
    "VfioBar2PinningStats",
    "__version__",
    "debug",
    "diagnostics",
    "get_chip_coordinates",
    "get_core_state_summary",
    "get_graduation_telemetry",
    "get_metric",
    "get_phase5_telemetry",
    "get_pmu_telemetry_snapshot",
    "get_sdk_c_api_capsule",
    "get_silicon_frontier_telemetry",
    "get_vfio_bar2_stats",
    "list_supported_metrics",
    "load_native_sdk_module",
    "sdk_slice",
    "tpumonitoring",
    "tpuz",
]
