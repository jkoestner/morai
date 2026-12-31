"""Tests for the SOA XTbML integration and fuzzy table search."""

from collections.abc import Iterator
from typing import Self

import pytest

from morai.integrations import soa
from morai.utils import helpers


def test_mortxml_from_id_ultimate_and_select() -> None:
    """MortXML loads 1D ultimate and 2D select & ultimate tables offline."""
    ult = soa.MortXML.from_id(1683, fetch=False)
    assert ult.ContentClassification.TableIdentity == 1683
    assert len(ult.Tables) == 1
    assert ult.Tables[0].Values.index.name == "Age"
    assert "vals" in ult.Tables[0].Values.columns

    sel_ult = soa.MortXML.from_id(3224, fetch=False)
    assert sel_ult.ContentClassification.TableIdentity == 3224
    assert "VBT" in sel_ult.ContentClassification.TableName.upper()
    assert len(sel_ult.Tables) == 2
    assert list(sel_ult.Tables[0].Values.index.names) == ["Age", "Duration"]
    assert sel_ult.Tables[0].MetaData.AxisDefs[1].MaxScaleValue == 25


def test_safe_parse_xml_blocks_doctype_and_entity() -> None:
    """XML with DOCTYPE or ENTITY declarations must be rejected."""
    with pytest.raises(ValueError, match="Unsafe XML"):
        soa.MortXML('<!DOCTYPE foo [<!ENTITY xxe "bar">]><XTbML/>')

    with pytest.raises(ValueError, match="non-empty"):
        soa.MortXML("   ")


def test_validate_table_id_rejects_invalid_values() -> None:
    """Only positive integers (excluding booleans) are valid SOA table IDs."""
    for bad_id in [0, -1, True, False, "3249", 3249.5, None]:
        with pytest.raises(ValueError, match="positive integer"):
            soa.MortXML.from_id(bad_id)  # type: ignore[arg-type]


def test_fetch_soa_xml_caches_locally_and_handles_errors(
    tmp_path, monkeypatch
) -> None:
    """fetch_soa_xml downloads, validates, caches locally, and handles 404/oversize."""
    monkeypatch.setattr(helpers, "FILES_PATH", tmp_path)
    soa._load_soa_xml_cached.cache_clear()

    sample_xml = (
        helpers.TESTS_PATH / "integrations" / "soa" / "xml" / "t1683.xml"
    ).read_bytes()

    class _FakeResponse:
        def __init__(self, status_code: int, body: bytes) -> None:
            self.status_code = status_code
            self._body = body

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args) -> bool:
            return False

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def iter_content(self, chunk_size: int = 65536) -> Iterator[bytes]:
            for i in range(0, len(self._body), chunk_size):
                yield self._body[i : i + chunk_size]

    # 1. Successful fetch caches to disk
    monkeypatch.setattr(
        soa.requests,
        "get",
        lambda url, timeout, stream: _FakeResponse(200, sample_xml),
    )
    fetched = soa.fetch_soa_xml(99999, save=True)
    assert "<TableIdentity>1683</TableIdentity>" in fetched
    cached_file = tmp_path / "integrations" / "soa" / "xml" / "t99999.xml"
    assert cached_file.is_file()

    # Now loads purely from disk with fetch=False
    loaded = soa.MortXML.from_id(99999, fetch=False)
    assert loaded.ContentClassification.TableIdentity == 1683

    # 2. HTTP 404 raises FileNotFoundError
    monkeypatch.setattr(
        soa.requests,
        "get",
        lambda url, timeout, stream: _FakeResponse(404, b""),
    )
    with pytest.raises(FileNotFoundError):
        soa.fetch_soa_xml(99998, save=False)

    # 3. Oversized payload raises ValueError
    monkeypatch.setattr(soa, "_MAX_XML_BYTES", 100)
    monkeypatch.setattr(
        soa.requests,
        "get",
        lambda url, timeout, stream: _FakeResponse(200, b"x" * 200),
    )
    with pytest.raises(ValueError, match="max allowed size"):
        soa.fetch_soa_xml(99997, save=False)


def test_catalog_and_build_catalog(tmp_path) -> None:
    """Bundled SOA catalog loads and build_catalog indexes XML directories."""
    catalog = soa.get_catalog()
    assert len(catalog) > 2500
    assert all({"id", "name", "type"}.issubset(e.keys()) for e in catalog[:10])

    fixture_dir = helpers.TESTS_PATH / "integrations" / "soa" / "xml"
    out_file = tmp_path / "soa_catalog.json"
    built = soa.build_catalog(fixture_dir, output_path=out_file)
    assert out_file.is_file()
    assert len(built) == 8
    assert [e["id"] for e in built] == sorted(e["id"] for e in built)


def test_search_tables_exact_token_and_fuzzy() -> None:
    """search_tables handles exact IDs, keywords, shorthands, and minor typos."""
    # Exact ID
    by_id = soa.search_tables("3249", limit=10)
    assert by_id[0]["id"] == 3249

    # Simple keyword
    by_vbt = soa.search_tables("vbt", limit=20)
    assert len(by_vbt) == 20
    assert all("vbt" in e["name"].lower() for e in by_vbt)

    # Order-independent multi-token query
    by_tokens = soa.search_tables("vbt 2015 male non smoker", limit=10)
    assert len(by_tokens) > 0
    top_name = by_tokens[0]["name"].lower()
    assert "2015" in top_name and "vbt" in top_name and "male" in top_name

    # Compact year shorthand ("vbt15" -> "2015 VBT")
    by_shorthand = soa.search_tables("vbt15", limit=10)
    assert any(
        "2015" in e["name"] and "vbt" in e["name"].lower() for e in by_shorthand
    )

    # Minor typo ("2015 vtb" -> "2015 VBT")
    by_typo = soa.search_tables("2015 vtb", limit=10)
    assert any("vbt" in e["name"].lower() for e in by_typo)

    # Empty query returns initial slice
    initial = soa.search_tables("", limit=15)
    assert len(initial) == 15


def test_dashboard_soa_dropdown_preserves_selected_and_fuzzy_search() -> None:
    """Dropdown options include fuzzy query in search field and keep selected ID."""
    opts = soa.build_dropdown_options(query="2015 vtb", selected_value=1683)
    values = [o["value"] for o in opts]
    assert 1683 in values
    assert all("2015 vtb" in o["search"] for o in opts)
