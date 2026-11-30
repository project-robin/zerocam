"""Configuration, environment loading, Drex, machine, and canonical MCS constants."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

# Drex Max v1.1+ constants
DREX_MODEL = "drex-max-v1.1"
DREX_MODEL_PREFIX = "drex-max"
DREX_ENDPOINT_PATH = "/v1/systemone"
DREX_COST_PER_1M_TOKENS = 0.03
DREX_MAX_STATE_TOKENS = 6000
DREX_MAX_IMAGES = 8
DREX_MAX_IMAGE_WIDTH_PX = 1024
DREX_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024  # 4 MiB
DREX_RETRY_STATUS_CODES = (429, 503, 504, 529)
DREX_FAIL_FAST_STATUS_CODES = (401, 402, 422)
DEFAULT_NACE_BASE_URL = "https://console.nace.ai"

# Post-Processor Dialects
SUPPORTED_POST_PROCESSORS = ("fanuc", "haas", "grbl")
DEFAULT_POST_PROCESSOR = "fanuc"

# 3-Axis Mill Machine Constants
MACHINE_MAX_POWER_KW = 11.0
MACHINE_MAX_RPM = 12000
MACHINE_RAPID_MM_MIN = 15000.0
MACHINE_TOOL_CHANGE_SEC = 6.0
MACHINE_SETUP_TIME_MIN = 15.0
LASER_SETUP_TIME_MIN = 10.0
MILL_OP10_SETUP_TIME_MIN = 25.0
MILL_EXTRA_SETUP_TIME_MIN = 15.0
MILL_3PLUS2_SETUP_TIME_MIN = 30.0
LATHE_SETUP_TIME_MIN = 20.0
ROUGH_DEFLECTION_LIMIT_MM = 0.05
FINISH_DEFLECTION_LIMIT_MM = 0.015
TIGHT_TOLERANCE_DEFLECTION_LIMIT_MM = 0.008

# 3+2 Indexed 5-Axis Machine Constants (Haas UMC-750 / 5-Axis Trunnion)
MACHINE_5AXIS_B_MIN_DEG = -35.0
MACHINE_5AXIS_B_MAX_DEG = 120.0
MACHINE_5AXIS_C_MIN_DEG = -360.0
MACHINE_5AXIS_C_MAX_DEG = 360.0
MACHINE_5AXIS_INDEX_TIME_SEC = 3.5
MACHINE_5AXIS_PLATTER_DIAMETER_MM = 500.0

# Shop Hourly & Setup Rates (USD/hr)
SHOP_HOURLY_RATES_USD: dict[str, float] = {
    "3_axis_mill": 85.0,
    "3plus2_indexed_5axis": 135.0,
    "2_axis_lathe": 95.0,
    "sheet_metal_laser": 120.0,
}
SHOP_SETUP_RATE_USD_PER_HR = 75.0

# Canonical Machining Coordinate System (MCS) Constants
# XY centered at (0, 0), part top at Z = 0.0, part bottom at Z = -dz
MCS_PART_TOP_Z = 0.0
MCS_TOP_FACING_ALLOWANCE_MM = 1.0
MCS_XY_STOCK_MARGIN_MM = 2.0
MCS_BOTTOM_CARRIER_HEIGHT_MM = 4.0
MCS_FIXTURE_KEEPOUT_Z_OFFSET_MM = -1.5  # Z <= -dz - 1.5mm is vise/fixture keep-out


def load_env(env_path: str | Path | None = None, override: bool = False) -> Path | None:
    """Load environment variables from .env without printing or exposing secret values."""
    candidate = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if candidate.is_file():
        load_dotenv(dotenv_path=candidate, override=override)
        return candidate
    return None


@dataclass(frozen=True)
class NaceConfig:
    """Nace / Drex API connection settings with redacted secret representation."""

    base_url: str = DEFAULT_NACE_BASE_URL
    _api_key: str = field(default="", repr=False)

    @property
    def api_key(self) -> str:
        """Return the configured NACE API key."""
        return self._api_key

    @property
    def has_api_key(self) -> bool:
        """Return True if a non-empty API key is configured."""
        return bool(self._api_key.strip())

    def __str__(self) -> str:
        masked = "***" if self.has_api_key else "<unset>"
        return f"NaceConfig(base_url={self.base_url!r}, api_key={masked})"


@dataclass(frozen=True)
class DrexConfig:
    """Drex Max v1.1 API limits, pricing, and retry configuration."""

    model: str = DREX_MODEL
    endpoint_path: str = DREX_ENDPOINT_PATH
    cost_per_1m_tokens: float = DREX_COST_PER_1M_TOKENS
    max_state_tokens: int = DREX_MAX_STATE_TOKENS
    max_images: int = DREX_MAX_IMAGES
    max_image_width_px: int = DREX_MAX_IMAGE_WIDTH_PX
    max_payload_bytes: int = DREX_MAX_PAYLOAD_BYTES
    retry_status_codes: tuple[int, ...] = DREX_RETRY_STATUS_CODES
    fail_fast_status_codes: tuple[int, ...] = DREX_FAIL_FAST_STATUS_CODES
    timeout_sec: float = 60.0


@dataclass(frozen=True)
class MachineConfig:
    """Machine-tool capability envelope (default: 3-axis vertical CNC mill)."""

    name: str = "3-axis-vertical-mill"
    max_power_kw: float = MACHINE_MAX_POWER_KW
    max_rpm: int = MACHINE_MAX_RPM
    rapid_mm_min: float = MACHINE_RAPID_MM_MIN
    tool_change_sec: float = MACHINE_TOOL_CHANGE_SEC
    setup_time_min: float = MACHINE_SETUP_TIME_MIN
    rough_deflection_limit_mm: float = ROUGH_DEFLECTION_LIMIT_MM
    finish_deflection_limit_mm: float = FINISH_DEFLECTION_LIMIT_MM


@dataclass(frozen=True)
class McsConfig:
    """Canonical Machining Coordinate System (MCS) geometry offsets."""

    xy_origin: tuple[float, float] = (0.0, 0.0)
    part_top_z: float = MCS_PART_TOP_Z
    top_facing_allowance: float = MCS_TOP_FACING_ALLOWANCE_MM
    xy_stock_margin: float = MCS_XY_STOCK_MARGIN_MM
    bottom_carrier_height: float = MCS_BOTTOM_CARRIER_HEIGHT_MM
    fixture_keepout_z_offset: float = MCS_FIXTURE_KEEPOUT_Z_OFFSET_MM

    def part_bottom_z(self, dz: float) -> float:
        """Return canonical part bottom Z coordinate (-dz)."""
        return -abs(float(dz))

    def fixture_keepout_max_z(self, dz: float) -> float:
        """Return upper Z boundary of vise/fixture keep-out (-dz - 1.5 mm)."""
        return self.part_bottom_z(dz) + self.fixture_keepout_z_offset

    def stock_bounds(
        self, dx: float, dy: float, dz: float
    ) -> tuple[float, float, float, float, float, float]:
        """Return raw stock (x_min, x_max, y_min, y_max, z_min, z_max) in canonical MCS."""
        half_x = abs(float(dx)) / 2.0 + self.xy_stock_margin
        half_y = abs(float(dy)) / 2.0 + self.xy_stock_margin
        z_max = self.part_top_z + self.top_facing_allowance
        z_min = self.part_bottom_z(dz) - self.bottom_carrier_height
        return (-half_x, half_x, -half_y, half_y, z_min, z_max)


@dataclass(frozen=True)
class ZeroCamConfig:
    """Top-level Zero-CAM runtime configuration."""

    nace: NaceConfig
    drex: DrexConfig = field(default_factory=DrexConfig)
    machine: MachineConfig = field(default_factory=MachineConfig)
    mcs: McsConfig = field(default_factory=McsConfig)


DREX_CONFIG = DrexConfig()
MACHINE_CONFIG = MachineConfig()
MCS_CONFIG = McsConfig()


def get_nace_config(env_path: str | Path | None = None) -> NaceConfig:
    """Load .env safely and return NaceConfig without leaking secret values."""
    load_env(env_path=env_path, override=False)
    raw_url = (os.getenv("NACE_BASE_URL") or DEFAULT_NACE_BASE_URL).strip()
    base_url = raw_url.rstrip("/") or DEFAULT_NACE_BASE_URL
    api_key = (os.getenv("NACE_API_KEY") or "").strip()
    return NaceConfig(base_url=base_url, _api_key=api_key)


def get_config(env_path: str | Path | None = None) -> ZeroCamConfig:
    """Return full ZeroCamConfig hydrated safely from .env and defaults."""
    return ZeroCamConfig(
        nace=get_nace_config(env_path=env_path),
        drex=DREX_CONFIG,
        machine=MACHINE_CONFIG,
        mcs=MCS_CONFIG,
    )
