"""Shop-floor documentation generators: Machinist Setup Sheets and AS9102-RevC FAI Plans."""

from __future__ import annotations

from zerocam.docs.fai_plan import generate_fai_plan
from zerocam.docs.setup_sheet import generate_setup_sheet

__all__ = ["generate_setup_sheet", "generate_fai_plan"]
