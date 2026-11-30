"""Gate 5 — Quote Math Invariants, FastAPI Backend & Web UI Build Tests.

Covers:
- CostBreakdown itemized sum (7 fields rounded to 2dp) == unit_cost_usd (± $0.01)
- unit_cost_usd × qty == total_cost_usd (± $0.01)
- Strict monotonic unit price decay across quantity tiers [1, 10, 50, 100] at part and assembly level
- DFM-rejected parts excluded from machinable subtotal and totals ($0.00)
- FastAPI server routes: GET /, GET /api/health, GET /api/fixtures, POST /api/compile, GET /api/artifacts/...
- Web UI builds cleanly (pnpm run build, tsc --noEmit, web/dist/index.html present)
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from zerocam.models import AssemblyQuote, CompileManifest, CostBreakdown
from zerocam.pipeline import compile_rfq
from zerocam.server import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RFQ_SIMPLE = PROJECT_ROOT / "fixtures" / "rfq_simple_bracket"
FIXTURES_ROOT = PROJECT_ROOT / "fixtures"
WEB_DIR = PROJECT_ROOT / "web"


# ---------------------------------------------------------------------------
# Quote math invariant helper
# ---------------------------------------------------------------------------

def _check_cost_breakdown_invariant(breakdown: CostBreakdown, qty: int, label: str) -> None:
    """Verify sum of 7 itemized fields rounded to 2dp == unit_cost_usd ± $0.01."""
    items = [
        round(breakdown.material_cost_usd, 2),
        round(breakdown.machining_cost_usd, 2),
        round(breakdown.setup_cost_usd, 2),
        round(breakdown.tooling_wear_cost_usd, 2),
        round(breakdown.finish_cost_usd, 2),
        round(breakdown.inspection_cost_usd, 2),
        round(breakdown.overhead_and_margin_usd, 2),
    ]
    item_sum = round(sum(items), 2)
    unit_cost = round(breakdown.unit_cost_usd, 2)
    assert abs(item_sum - unit_cost) <= 0.01, (
        f"{label}: itemized sum ${item_sum:.2f} ≠ unit_cost_usd ${unit_cost:.2f} "
        f"(diff ${abs(item_sum - unit_cost):.4f})"
    )
    total_cost = round(breakdown.total_cost_usd, 2)
    expected_total = round(unit_cost * qty, 2)
    assert abs(total_cost - expected_total) <= 0.01, (
        f"{label}: total_cost ${total_cost:.2f} ≠ unit×qty ${expected_total:.2f}"
    )


# ---------------------------------------------------------------------------
# Module-Scoped Fixtures (Compile + FastAPI Client)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def simple_quote_manifest(tmp_path_factory: pytest.TempPathFactory) -> CompileManifest:
    out = tmp_path_factory.mktemp("quote_simple")
    return compile_rfq(
        RFQ_SIMPLE,
        output_dir=out,
        job_id="gate5_simple_quote",
    )


@pytest.fixture(scope="module")
def api_test_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    out_root = tmp_path_factory.mktemp("api_out")
    app = create_app(
        out_root=out_root,
        fixtures_root=FIXTURES_ROOT,
        web_dist_dir=WEB_DIR / "dist",
    )
    return TestClient(app)


@pytest.fixture(scope="module")
def brutal_api_compile_payload(api_test_client: TestClient) -> dict:
    """Execute live POST /api/compile for rfq_brutal_assembly once and share across Gate 5."""
    resp = api_test_client.post("/api/compile", json={"fixture": "rfq_brutal_assembly"})
    assert resp.status_code == 200, f"POST /api/compile failed: {resp.status_code} {resp.text}"
    return resp.json()


@pytest.fixture(scope="module")
def brutal_quote(brutal_api_compile_payload: dict) -> AssemblyQuote:
    manifest = CompileManifest.model_validate(brutal_api_compile_payload)
    assert manifest.quote is not None
    return manifest.quote


# ---------------------------------------------------------------------------
# Quote invariants on simple_bracket
# ---------------------------------------------------------------------------

class TestSimpleBracketQuoteMath:
    """Quote math invariants for simple_bracket (single body)."""

    def test_quote_has_one_part(self, simple_quote_manifest: CompileManifest) -> None:
        quote = simple_quote_manifest.quote
        assert quote is not None
        assert len(quote.part_quotes) == 1
        assert quote.part_quotes[0].status == "quoted"

    def test_part_cost_breakdown_invariant(self, simple_quote_manifest: CompileManifest) -> None:
        pq = simple_quote_manifest.quote.part_quotes[0]
        assert pq.cost_breakdown is not None
        _check_cost_breakdown_invariant(pq.cost_breakdown, pq.requested_quantity, pq.body_name)

    def test_quantity_breaks_monotonic_decay(self, simple_quote_manifest: CompileManifest) -> None:
        pq = simple_quote_manifest.quote.part_quotes[0]
        breaks = sorted(pq.quantity_breaks, key=lambda b: b.quantity)
        assert [b.quantity for b in breaks] == [1, 10, 50, 100]
        prices = [b.unit_price_usd for b in breaks]
        for i in range(len(prices) - 1):
            assert prices[i] > prices[i + 1], (
                f"Unit price NOT strictly decreasing at qty {breaks[i].quantity}->{breaks[i+1].quantity}: "
                f"${prices[i]:.2f} <= ${prices[i + 1]:.2f}"
            )

    def test_quantity_break_total_math(self, simple_quote_manifest: CompileManifest) -> None:
        pq = simple_quote_manifest.quote.part_quotes[0]
        for qb in pq.quantity_breaks:
            expected = round(qb.unit_price_usd * qb.quantity, 2)
            assert abs(qb.total_price_usd - expected) <= 0.01, (
                f"qty={qb.quantity}: total ${qb.total_price_usd:.2f} ≠ "
                f"unit ${qb.unit_price_usd:.2f} × {qb.quantity} = ${expected:.2f}"
            )

    def test_quantity_break_cost_breakdown_invariants(self, simple_quote_manifest: CompileManifest) -> None:
        pq = simple_quote_manifest.quote.part_quotes[0]
        for qb in pq.quantity_breaks:
            assert qb.cost_breakdown is not None
            _check_cost_breakdown_invariant(
                qb.cost_breakdown,
                qb.quantity,
                f"{pq.body_name}@qty{qb.quantity}",
            )

    def test_quote_files_and_certificates_on_disk(self, simple_quote_manifest: CompileManifest) -> None:
        quote = simple_quote_manifest.quote
        assert quote.quote_json_path and Path(quote.quote_json_path).is_file()
        assert quote.quote_md_path and Path(quote.quote_md_path).is_file()
        md_text = Path(quote.quote_md_path).read_text(encoding="utf-8")
        cert = quote.part_quotes[0].verification_certificate_hash
        assert cert and len(cert) == 64
        assert cert in md_text, "quote.md must contain Verification Proof Certificate SHA-256 hash"


# ---------------------------------------------------------------------------
# Quote invariants on brutal_assembly (multi-body + DFM rejection)
# ---------------------------------------------------------------------------

class TestBrutalAssemblyQuoteMath:
    """Quote math invariants for brutal_assembly (4 bodies, 1 rejected)."""

    def test_four_part_quotes(self, brutal_quote: AssemblyQuote) -> None:
        assert len(brutal_quote.part_quotes) == 4

    def test_dfm_rejected_excluded_from_totals(self, brutal_quote: AssemblyQuote) -> None:
        rejected = [pq for pq in brutal_quote.part_quotes if pq.status == "dfm_rejected"]
        assert len(rejected) == 1
        assert rejected[0].body_name == "dfm_trap_housing"
        assert rejected[0].total_price_usd == 0.0
        assert rejected[0].unit_price_usd == 0.0

    def test_machinable_subtotal_matches_parts(self, brutal_quote: AssemblyQuote) -> None:
        machinable = [pq for pq in brutal_quote.part_quotes if pq.status == "quoted"]
        assert len(machinable) == 3
        expected = round(sum(pq.total_price_usd for pq in machinable), 2)
        assert abs(brutal_quote.subtotal_machinable_usd - expected) < 0.02
        assert abs(brutal_quote.total_price_usd - expected) < 0.02

    def test_all_machinable_cost_breakdown_invariants(self, brutal_quote: AssemblyQuote) -> None:
        for pq in brutal_quote.part_quotes:
            if pq.status == "quoted":
                assert pq.cost_breakdown is not None
                _check_cost_breakdown_invariant(pq.cost_breakdown, pq.requested_quantity, pq.body_name)
                for qb in pq.quantity_breaks:
                    assert qb.cost_breakdown is not None
                    _check_cost_breakdown_invariant(
                        qb.cost_breakdown,
                        qb.quantity,
                        f"{pq.body_name}@qty{qb.quantity}",
                    )

    def test_assembly_quantity_breaks_monotonic(self, brutal_quote: AssemblyQuote) -> None:
        breaks = sorted(brutal_quote.quantity_breaks, key=lambda b: b.quantity)
        assert [b.quantity for b in breaks] == [1, 10, 50, 100]
        prices = [b.unit_price_usd for b in breaks]
        for i in range(len(prices) - 1):
            assert prices[i] > prices[i + 1], (
                f"Assembly unit price NOT strictly decreasing: "
                f"${prices[i]:.2f} <= ${prices[i + 1]:.2f}"
            )
            expected = round(breaks[i].unit_price_usd * breaks[i].quantity, 2)
            assert abs(breaks[i].total_price_usd - expected) <= 0.01

    def test_part_level_breaks_monotonic(self, brutal_quote: AssemblyQuote) -> None:
        for pq in brutal_quote.part_quotes:
            if pq.status != "quoted":
                continue
            breaks = sorted(pq.quantity_breaks, key=lambda b: b.quantity)
            assert [b.quantity for b in breaks] == [1, 10, 50, 100]
            prices = [b.unit_price_usd for b in breaks]
            for i in range(len(prices) - 1):
                assert prices[i] > prices[i + 1], (
                    f"{pq.body_name}: unit price NOT strictly decreasing at qty {breaks[i].quantity}->{breaks[i+1].quantity}: "
                    f"${prices[i]:.2f} <= ${prices[i + 1]:.2f}"
                )


# ---------------------------------------------------------------------------
# Web UI build & FastAPI backend route smoke checks
# ---------------------------------------------------------------------------

class TestWebUIBuild:
    """Verify the web frontend compiles cleanly."""

    def test_pnpm_build_exits_zero(self) -> None:
        assert (WEB_DIR / "package.json").is_file(), "web/package.json missing"
        result = subprocess.run(
            ["pnpm", "run", "build"],
            cwd=str(WEB_DIR),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, (
            f"pnpm run build failed (exit {result.returncode}):\n{result.stderr[-500:]}"
        )

    def test_tsc_no_emit_exits_zero(self) -> None:
        assert (WEB_DIR / "tsconfig.json").is_file(), "web/tsconfig.json missing"
        result = subprocess.run(
            ["pnpm", "exec", "tsc", "--noEmit"],
            cwd=str(WEB_DIR),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, (
            f"tsc --noEmit failed (exit {result.returncode}):\n{result.stderr[-500:]}"
        )

    def test_web_dist_has_index_html(self) -> None:
        """After build, web/dist/index.html must exist."""
        index = WEB_DIR / "dist" / "index.html"
        assert index.is_file(), "web/dist/index.html not found after build"


class TestFastApiBackendRoutes:
    """Verify FastAPI /api/health, /api/fixtures, /api/compile, /api/artifacts, and static SPA."""

    def test_health_endpoint(self, api_test_client: TestClient) -> None:
        resp = api_test_client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["drex_model"] == "drex-max-v1.1"
        assert data["nace_configured"] is True

    def test_fixtures_endpoint(self, api_test_client: TestClient) -> None:
        resp = api_test_client.get("/api/fixtures")
        assert resp.status_code == 200
        ids = {f["id"] for f in resp.json()["fixtures"]}
        assert {"rfq_simple_bracket", "rfq_brutal_assembly"} <= ids

    def test_spa_root_serves_html(self, api_test_client: TestClient) -> None:
        resp = api_test_client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        assert "<div" in resp.text or "<!doctype html>" in resp.text.lower()

    def test_artifacts_endpoint_serves_nc_and_quote_and_blocks_traversal(
        self,
        api_test_client: TestClient,
        brutal_api_compile_payload: dict,
    ) -> None:
        job_id = brutal_api_compile_payload["job_id"]
        files = brutal_api_compile_payload["artifacts"]["files"]
        assert len(files) >= 10

        nc_entry = next(f for f in files if f["kind"] == "nc")
        r_inline = api_test_client.get(nc_entry["url"])
        assert r_inline.status_code == 200
        assert "G90" in r_inline.text or "%" in r_inline.text

        r_dl = api_test_client.get(f"{nc_entry['url']}?download=1")
        assert r_dl.status_code == 200
        assert "attachment" in r_dl.headers.get("content-disposition", "").lower()

        r_quote = api_test_client.get(f"/api/artifacts/{job_id}/quote.md")
        assert r_quote.status_code == 200
        assert "Verification Proof Certificates" in r_quote.text

        r_trav = api_test_client.get(f"/api/artifacts/{job_id}/../../pyproject.toml")
        assert r_trav.status_code in (400, 404)
