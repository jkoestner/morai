"""
SOA Mortality and Other Rate Tables (XTbML) integration.

Provides a lightweight, Pandas 4-safe parser for ACORD XTbML XML files hosted
at https://mort.soa.org/, local disk + in-memory caching, and fuzzy search
over the SOA table catalog.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from morai.utils import custom_logger, helpers

logger = custom_logger.setup_logging(__name__)

SOA_BASE_URL = "https://mort.soa.org/data/t{table_id}.xml"
_REQUEST_TIMEOUT = (10, 30)
_MAX_XML_BYTES = 5 * 1024 * 1024  # 5 MB safety cap
_BUNDLED_CATALOG_PATH = Path(__file__).resolve().parent / "soa_catalog.json"
_UNSAFE_XML_PATTERN = re.compile(r"<!\s*(DOCTYPE|ENTITY)\b", re.IGNORECASE)
_TOKEN_SPLIT_PATTERN = re.compile(r"[a-zA-Z]+|\d+")
_TOKEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "ns": ("nonsmoker", "non-smoker", "non smoker"),
    "smk": ("smoker",),
    "sm": ("smoker",),
    "ult": ("ultimate",),
    "sel": ("select",),
    "juv": ("juvenile",),
    "mi": ("improvement", "mortality improvement"),
}


# ------------------------------------------------------------------ #
# XTbML dataclasses & parser                                          #
# ------------------------------------------------------------------ #


@dataclass
class AxisDef:
    """Corresponds to the XTbML ``<AxisDef>`` element."""

    ScaleType: str
    AxisName: str
    MinScaleValue: int
    MaxScaleValue: int
    Increment: int


@dataclass
class MetaData:
    """Corresponds to the XTbML ``<MetaData>`` element."""

    ScalingFactor: float
    DataType: str
    Nation: str
    TableDescription: str
    AxisDefs: list[AxisDef]


@dataclass
class Table:
    """Corresponds to the XTbML ``<Table>`` element."""

    MetaData: MetaData
    Values: pd.DataFrame


@dataclass
class ContentClassification:
    """Corresponds to the XTbML ``<ContentClassification>`` element."""

    TableIdentity: int
    ProviderDomain: str
    ProviderName: str
    TableReference: str
    ContentType: str
    TableName: str
    TableDescription: str
    Comments: str
    KeyWords: list[str]


class MortXML:
    """
    Parser and container for SOA XTbML mortality tables.

    Represents the ``<XTbML>`` root element used by tables hosted at
    https://mort.soa.org/.

    Attributes
    ----------
    ContentClassification : ContentClassification
        Metadata describing the table identity, name, type, and description.
    Tables : list[Table]
        Parsed rate table(s) (1 for ultimate/aggregate, 2 for select & ultimate).

    """

    def __init__(self, xml_str: str) -> None:
        """
        Parse an XTbML XML string into structured metadata and DataFrames.

        Parameters
        ----------
        xml_str : str
            Raw XTbML XML document string.

        """
        root = _safe_parse_xml(xml_str)
        cc_el = root.find("./ContentClassification")
        if cc_el is None:
            raise ValueError("Missing <ContentClassification> element in SOA XML.")
        self.ContentClassification: ContentClassification = (
            _parse_content_classification(cc_el)
        )
        self.Tables: list[Table] = _parse_tables(root)

    @classmethod
    def from_xml(cls, xml_str: str) -> MortXML:
        """Create a ``MortXML`` object from an XML string."""
        return cls(xml_str)

    @classmethod
    def from_path(cls, xml_path: str | Path) -> MortXML:
        """Create a ``MortXML`` object from a local XTbML file path."""
        path = Path(xml_path)
        if not path.is_file():
            raise FileNotFoundError(f"SOA XML file not found: {path}")
        return cls(path.read_text(encoding="utf-8"))

    @classmethod
    def from_id(cls, table_id: int, fetch: bool = True) -> MortXML:
        """
        Load a ``MortXML`` table by its SOA ``TableIdentity`` integer.

        Looks up the in-memory LRU cache first, then local XML cache
        (``FILES_PATH / 'integrations' / 'soa' / 'xml'``), then bundled test
        fixtures, and finally fetches from ``mort.soa.org`` if ``fetch=True``.

        Parameters
        ----------
        table_id : int
            Positive SOA ``TableIdentity`` integer (e.g. ``3249``).
        fetch : bool, optional (default=True)
            Whether to download the XML from ``mort.soa.org`` if not cached
            locally.

        Returns
        -------
        mort_xml : MortXML
            Parsed SOA table object.

        """
        _validate_table_id(table_id)
        cache_dir = str(get_soa_xml_dir())
        return _load_soa_xml_cached(table_id, cache_dir, fetch)


def _validate_table_id(table_id: Any) -> int:
    """Ensure ``table_id`` is a positive integer (rejecting booleans/strings)."""
    if not isinstance(table_id, int) or isinstance(table_id, bool) or table_id <= 0:
        raise ValueError(f"SOA table_id must be a positive integer, got {table_id!r}")
    return table_id


def _safe_parse_xml(xml_str: str) -> ET.Element:
    """Parse an XML string while rejecting DTD/ENTITY declarations."""
    if not isinstance(xml_str, str) or not xml_str.strip():
        raise ValueError("XML content must be a non-empty string.")
    if _UNSAFE_XML_PATTERN.search(xml_str):
        raise ValueError("Unsafe XML construct (DOCTYPE/ENTITY) is not permitted.")
    try:
        return ET.fromstring(xml_str)
    except ET.ParseError as e:
        raise ValueError(f"Failed to parse SOA XML: {e}") from e


def _find_text(element: ET.Element, path: str, default: str = "") -> str:
    """Safely extract text from a child XML element."""
    child = element.find(path)
    if child is None or child.text is None:
        return default
    return child.text


def _parse_axis_def(axis_def: ET.Element) -> AxisDef:
    """Parse an ``<AxisDef>`` element."""
    return AxisDef(
        ScaleType=_find_text(axis_def, "./ScaleType"),
        AxisName=_find_text(axis_def, "./AxisName"),
        MinScaleValue=int(_find_text(axis_def, "./MinScaleValue", "0")),
        MaxScaleValue=int(_find_text(axis_def, "./MaxScaleValue", "0")),
        Increment=int(_find_text(axis_def, "./Increment", "1")),
    )


def _parse_metadata(metadata: ET.Element) -> MetaData:
    """Parse a ``<MetaData>`` element."""
    return MetaData(
        ScalingFactor=float(_find_text(metadata, "./ScalingFactor", "0")),
        DataType=_find_text(metadata, "./DataType"),
        Nation=_find_text(metadata, "./Nation"),
        TableDescription=_find_text(metadata, "./TableDescription"),
        AxisDefs=[
            _parse_axis_def(axis_def) for axis_def in metadata.findall("./AxisDef")
        ],
    )


def _parse_axis_values(axis: ET.Element) -> pd.DataFrame:
    """Parse an ``<Axis>`` element into a Pandas 4-safe indexed DataFrame."""
    ys = list(axis.iter("Y"))
    ts = [int(y.attrib["t"]) for y in ys if y.text]
    vals = [float(y.text) for y in ys if y.text]
    if "t" in axis.attrib:
        row_t = int(axis.attrib["t"])
        df = pd.DataFrame(
            {"Age": [row_t] * len(vals), "Duration": ts, "vals": vals}
        )
        return df.set_index(["Age", "Duration"])
    df = pd.DataFrame({"Age": ts, "vals": vals})
    return df.set_index("Age")


def _parse_values(table_el: ET.Element) -> pd.DataFrame:
    """Parse all ``<Axis>`` elements under ``<Values>`` into a DataFrame."""
    axes = table_el.findall("./Values/Axis")
    if not axes:
        return pd.DataFrame(columns=["vals"])
    dfs = [_parse_axis_values(axis) for axis in axes]
    return pd.concat(dfs)


def _parse_tables(root: ET.Element) -> list[Table]:
    """Parse all ``<Table>`` elements from the XTbML root."""
    parsed_tables: list[Table] = []
    for table_el in root.findall("./Table"):
        md_el = table_el.find("./MetaData")
        if md_el is None:
            raise ValueError("Missing <MetaData> element inside <Table>.")
        parsed_tables.append(
            Table(MetaData=_parse_metadata(md_el), Values=_parse_values(table_el))
        )
    return parsed_tables


def _parse_content_classification(cc: ET.Element) -> ContentClassification:
    """Parse a ``<ContentClassification>`` element."""
    return ContentClassification(
        TableIdentity=int(_find_text(cc, "./TableIdentity", "0")),
        ProviderDomain=_find_text(cc, "./ProviderDomain"),
        ProviderName=_find_text(cc, "./ProviderName"),
        TableReference=_find_text(cc, "./TableReference"),
        ContentType=_find_text(cc, "./ContentType"),
        TableName=_find_text(cc, "./TableName"),
        TableDescription=_find_text(cc, "./TableDescription"),
        Comments=_find_text(cc, "./Comments"),
        KeyWords=[kw.text for kw in cc.findall("./KeyWord") if kw.text is not None],
    )


# ------------------------------------------------------------------ #
# Local cache & mort.soa.org fetching                                 #
# ------------------------------------------------------------------ #


def get_soa_xml_dir() -> Path:
    """Return the local directory used to cache downloaded SOA XML files."""
    return helpers.FILES_PATH / "integrations" / "soa" / "xml"


def _find_local_xml(table_id: int, cache_dir: Path) -> Path | None:
    """Look for a cached SOA XML file locally (user cache, then test fixtures)."""
    candidates = [
        cache_dir / f"t{table_id}.xml",
        helpers.TESTS_PATH / "integrations" / "soa" / "xml" / f"t{table_id}.xml",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def fetch_soa_xml(table_id: int, save: bool = True) -> str:
    """
    Download an XTbML table XML file from ``mort.soa.org``.

    Parameters
    ----------
    table_id : int
        Positive SOA ``TableIdentity`` integer.
    save : bool, optional (default=True)
        Whether to save the downloaded XML into the local SOA cache directory.

    Returns
    -------
    xml_str : str
        Validated raw XML document string.

    """
    _validate_table_id(table_id)
    url = SOA_BASE_URL.format(table_id=table_id)
    logger.info(f"fetching SOA table {table_id} from {url}")

    with requests.get(url, timeout=_REQUEST_TIMEOUT, stream=True) as response:
        if response.status_code == 404:
            raise FileNotFoundError(f"SOA table {table_id} not found at {url}")
        response.raise_for_status()

        chunks: list[bytes] = []
        total_bytes = 0
        for chunk in response.iter_content(chunk_size=65536):
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > _MAX_XML_BYTES:
                raise ValueError(
                    f"SOA table {table_id} response exceeded max allowed size."
                )
            chunks.append(chunk)

    xml_str = b"".join(chunks).decode("utf-8", errors="replace")
    # Validate XML structure before caching
    _safe_parse_xml(xml_str)

    if save:
        cache_dir = get_soa_xml_dir()
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / f"t{table_id}.xml").write_text(xml_str, encoding="utf-8")
        except OSError as e:
            logger.warning(f"Could not cache SOA table {table_id} locally: {e}")

    return xml_str


@lru_cache(maxsize=64)
def _load_soa_xml_cached(
    table_id: int, cache_dir_str: str, fetch: bool = True
) -> MortXML:
    """Load and parse a SOA XML table by ID with in-memory LRU caching."""
    local_path = _find_local_xml(table_id, Path(cache_dir_str))
    if local_path is not None:
        return MortXML.from_path(local_path)
    if not fetch:
        raise FileNotFoundError(
            f"SOA table {table_id} not found locally in {cache_dir_str}"
        )
    xml_str = fetch_soa_xml(table_id=table_id, save=True)
    return MortXML.from_xml(xml_str)


# ------------------------------------------------------------------ #
# Catalog & fuzzy search                                              #
# ------------------------------------------------------------------ #


def _get_catalog_path() -> Path:
    """Return user SOA catalog path if present, otherwise bundled catalog."""
    user_catalog = helpers.FILES_PATH / "integrations" / "soa" / "soa_catalog.json"
    if user_catalog.is_file():
        return user_catalog
    return _BUNDLED_CATALOG_PATH


@lru_cache(maxsize=2)
def _load_catalog_cached(
    catalog_path_str: str, mtime_ns: int
) -> tuple[dict[str, Any], ...]:
    """Load the SOA table metadata catalog from disk."""
    del mtime_ns  # cache invalidation key
    raw = json.loads(Path(catalog_path_str).read_text(encoding="utf-8"))
    return tuple(raw)


@lru_cache(maxsize=2)
def _load_search_index_cached(
    catalog_path_str: str, mtime_ns: int
) -> tuple[tuple[dict[str, Any], str, str, str, tuple[str, ...]], ...]:
    """Precompute lowercased searchable text and tokens for fast fuzzy search."""
    catalog = _load_catalog_cached(catalog_path_str, mtime_ns)
    indexed: list[tuple[dict[str, Any], str, str, str, tuple[str, ...]]] = []
    for entry in catalog:
        id_str = str(entry["id"])
        name_lower = entry["name"].lower()
        type_lower = entry.get("type", "").lower()
        searchable = f"{id_str} {name_lower} {type_lower}"
        tokens = tuple(_TOKEN_SPLIT_PATTERN.findall(searchable))
        indexed.append((entry, id_str, name_lower, searchable, tokens))
    return tuple(indexed)


def get_catalog() -> list[dict[str, Any]]:
    """
    Return the SOA mortality table catalog (``id``, ``name``, ``type``).

    Returns
    -------
    catalog : list[dict]
        List of table metadata dictionaries sorted by ``id``.

    """
    catalog_path = _get_catalog_path()
    if not catalog_path.is_file():
        logger.warning(f"SOA catalog file not found at {catalog_path}")
        return []
    mtime_ns = catalog_path.stat().st_mtime_ns
    return list(_load_catalog_cached(str(catalog_path), mtime_ns))


def get_catalog_by_id() -> dict[int, dict[str, Any]]:
    """Return the SOA table catalog indexed by integer ``TableIdentity``."""
    return {entry["id"]: entry for entry in get_catalog()}


def build_catalog(
    xml_dir: str | Path, output_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """
    Build a compact SOA metadata catalog JSON from a folder of ``t*.xml`` files.

    Parameters
    ----------
    xml_dir : str | Path
        Directory containing ``t<id>.xml`` XTbML files.
    output_path : str | Path | None, optional
        If provided, writes the sorted catalog JSON to this file.

    Returns
    -------
    catalog : list[dict]
        Sorted list of ``{"id": int, "name": str, "type": str}`` entries.

    """
    xml_path = Path(xml_dir)
    catalog: list[dict[str, Any]] = []
    for file in xml_path.glob("t*.xml"):
        with open(file, "r", encoding="utf-8", errors="ignore") as fh:
            head = fh.read(4096)
        tid_m = re.search(r"<TableIdentity>(\d+)</TableIdentity>", head)
        tname_m = re.search(r"<TableName>(.*?)</TableName>", head, re.DOTALL)
        ttype_m = re.search(r"<ContentType>(.*?)</ContentType>", head, re.DOTALL)
        if tid_m and tname_m:
            catalog.append(
                {
                    "id": int(tid_m.group(1)),
                    "name": " ".join(tname_m.group(1).split()),
                    "type": " ".join(ttype_m.group(1).split()) if ttype_m else "",
                }
            )
    catalog.sort(key=lambda item: item["id"])

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(catalog, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
    return catalog


def _is_year_shorthand_match(tok: str, name_lower: str) -> bool:
    """Return True if a 2-digit numeric token matches a 19xx/20xx year in name."""
    return tok.isdigit() and len(tok) == 2 and (
        f"20{tok}" in name_lower or f"19{tok}" in name_lower
    )


def _token_matches_exact(tok: str, name_lower: str, searchable: str) -> bool:
    """Return True if token matches searchable text, year shorthand, or synonym."""
    if tok in searchable:
        return True
    if _is_year_shorthand_match(tok, name_lower):
        return True
    synonyms = _TOKEN_SYNONYMS.get(tok)
    if synonyms and any(syn in searchable for syn in synonyms):
        return True
    return False


def _score_entry_fast(
    query_lower: str,
    query_tokens: list[str],
    id_str: str,
    name_lower: str,
    searchable: str,
) -> float:
    """Fast exact / substring / multi-token scoring (no SequenceMatcher)."""
    if query_lower == id_str:
        return 1000.0
    if query_lower.isdigit() and id_str.startswith(query_lower):
        return 900.0 - len(id_str)
    if query_lower in name_lower:
        pos_bonus = 50.0 if name_lower.startswith(query_lower) else 0.0
        length_bonus = max(0.0, 20.0 - len(name_lower) * 0.1)
        return 800.0 + pos_bonus + length_bonus
    if query_tokens and all(
        _token_matches_exact(tok, name_lower, searchable) for tok in query_tokens
    ):
        length_bonus = max(0.0, 20.0 - len(name_lower) * 0.1)
        return 600.0 + length_bonus
    return 0.0


def _score_entry_fuzzy(
    query_lower: str,
    query_tokens: list[str],
    name_lower: str,
    searchable: str,
    entry_tokens: tuple[str, ...],
) -> float:
    """Typo-tolerant fuzzy fallback scoring (digits require exact/year match)."""
    if query_tokens and entry_tokens:
        token_scores: list[float] = []
        for qtok in query_tokens:
            if _token_matches_exact(qtok, name_lower, searchable):
                token_scores.append(1.0)
            elif qtok.isdigit():
                # Never fuzzily match years/IDs like "2015" against "2001"
                return 0.0
            else:
                qlen = len(qtok)
                best = 0.0
                for etok in entry_tokens:
                    if etok.isdigit() or abs(len(etok) - qlen) > 3:
                        continue
                    sim = SequenceMatcher(None, qtok, etok).ratio()
                    best = max(best, sim)
                if best < 0.65:
                    return 0.0
                token_scores.append(best)
        avg_score = sum(token_scores) / len(token_scores)
        if avg_score >= 0.72:
            return 300.0 + avg_score * 200.0

    if not query_lower.isdigit():
        whole_sim = SequenceMatcher(None, query_lower, name_lower).ratio()
        if whole_sim >= 0.6:
            return whole_sim * 200.0
    return 0.0


def search_tables(
    query: str = "",
    limit: int = 50,
    content_type: str | None = None,
) -> list[dict[str, Any]]:
    """
    Search the SOA mortality table catalog using exact, multi-token, and fuzzy matching.

    Supports numeric IDs (``"3249"``), order-independent keywords
    (``"vbt 2015 male ns"``), compact year shorthands (``"vbt15"``), and minor
    typos (``"2015 vtb"``).

    Parameters
    ----------
    query : str, optional (default="")
        User search string. If blank, returns the first ``limit`` catalog rows.
    limit : int, optional (default=50)
        Maximum number of matching tables to return.
    content_type : str | None, optional
        Optional exact ``ContentType`` filter (case-insensitive).

    Returns
    -------
    results : list[dict]
        Matching catalog entries ``{"id", "name", "type"}`` ranked by relevance.

    """
    catalog_path = _get_catalog_path()
    if not catalog_path.is_file():
        return []
    indexed = _load_search_index_cached(
        str(catalog_path), catalog_path.stat().st_mtime_ns
    )
    if content_type:
        ct_lower = content_type.strip().lower()
        indexed = tuple(
            row for row in indexed if row[0].get("type", "").lower() == ct_lower
        )

    query_clean = query.strip().lower() if isinstance(query, str) else ""
    if not query_clean:
        return [row[0] for row in indexed[:limit]]

    query_tokens = _TOKEN_SPLIT_PATTERN.findall(query_clean)

    # Pass 1: fast exact / substring / multi-token matching (~2-5 ms)
    scored: list[tuple[float, dict[str, Any]]] = []
    unmatched: list[tuple[dict[str, Any], str, str, str, tuple[str, ...]]] = []
    for row in indexed:
        entry, id_str, name_lower, searchable, _ = row
        score = _score_entry_fast(
            query_clean, query_tokens, id_str, name_lower, searchable
        )
        if score > 0.0:
            scored.append((score, entry))
        else:
            unmatched.append(row)

    # Pass 2: fuzzy fallback only when fast pass found fewer than `limit` matches
    if len(scored) < limit:
        for entry, _, name_lower, searchable, entry_tokens in unmatched:
            score = _score_entry_fuzzy(
                query_clean, query_tokens, name_lower, searchable, entry_tokens
            )
            if score > 0.0:
                scored.append((score, entry))

    scored.sort(key=lambda item: (-item[0], item[1]["id"]))
    return [entry for _, entry in scored[:limit]]


def _format_dropdown_option(entry: dict[str, Any], query: str = "") -> dict[str, Any]:
    """Format an SOA catalog entry for Dash Dropdown with fuzzy search support."""
    label = f"{entry['id']} - {entry['name']}"
    search_tokens = f"{entry['id']} {entry['name']} {entry.get('type', '')}"
    if query:
        search_tokens = f"{query} {search_tokens}"
    return {"label": label, "value": entry["id"], "search": search_tokens}


def build_dropdown_options(
    query: str | None = None,
    selected_value: int | str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """
    Build fuzzy-matched Dash Dropdown options while preserving the selected ID.

    Includes ``query`` in each option's ``search`` field so client-side
    substring filtering does not hide server-side fuzzy matches.
    """
    query_str = query.strip() if isinstance(query, str) else ""
    matches = search_tables(query=query_str, limit=limit)
    options = [_format_dropdown_option(entry, query=query_str) for entry in matches]

    if (
        isinstance(selected_value, int)
        and not isinstance(selected_value, bool)
        and all(opt["value"] != selected_value for opt in options)
    ):
        selected_entry = get_catalog_by_id().get(selected_value)
        if selected_entry is not None:
            options.insert(0, _format_dropdown_option(selected_entry, query=query_str))
        else:
            options.insert(
                0,
                {
                    "label": str(selected_value),
                    "value": selected_value,
                    "search": f"{query_str} {selected_value}".strip(),
                },
            )
    return options
