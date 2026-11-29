"""Download INGEMMET's inventory of geological hazards.

The server sends only its own certificate, not the Sectigo intermediate, so TLS
verification fails with the default CAs. `sectigo_ov_r36.pem` is that
intermediate, as Sectigo publishes it at the AIA URL of the server certificate.
"""

import datetime as dt
import json
import ssl
from collections.abc import Iterator
from pathlib import Path

import certifi
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LAYER_URL = (
    "https://geocatmin.ingemmet.gob.pe/arcgis/rest/services/"
    "SERV_PELIGROS_GEOLOGICOS/MapServer/0"
)
DEFAULT_WHERE = "NM_DPTO='Ancash'"
INTERMEDIATE_CA = Path(__file__).with_name("sectigo_ov_r36.pem")

# The layer returns up to 2000 records per query but does not support
# `resultOffset`, so queries ask for batches of `OBJECTID`.
PAGE_SIZE = 500
TIMEOUT = (10, 60)
RETRIES = 5


class _TlsAdapter(HTTPAdapter):
    def __init__(self, context: ssl.SSLContext, **kwargs):
        self._context = context
        super().__init__(**kwargs)

    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, ssl_context=self._context, **kwargs)


def make_session(ca_file: Path | None = INTERMEDIATE_CA) -> requests.Session:
    """Session that retries and verifies TLS with certifi plus the intermediate."""
    context = ssl.create_default_context(cafile=certifi.where())
    if ca_file is not None:
        context.load_verify_locations(cafile=str(ca_file))
    retry = Retry(
        total=RETRIES,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session = requests.Session()
    session.mount("https://", _TlsAdapter(context, max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    return session


def get_json(session: requests.Session, url: str, params: dict) -> dict:
    """GET with a timeout. ArcGIS reports errors with HTTP 200."""
    response = session.get(url, params={**params, "f": "json"}, timeout=TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise RuntimeError(f"The service returned {payload['error']}")
    return payload


def fetch_layer(session: requests.Session, layer_url: str = LAYER_URL) -> dict:
    return get_json(session, layer_url, {})


def object_ids(
    session: requests.Session, where: str, layer_url: str = LAYER_URL
) -> list[int]:
    payload = get_json(
        session, f"{layer_url}/query", {"where": where, "returnIdsOnly": "true"}
    )
    return sorted(payload["objectIds"] or [])


def iter_features(
    session: requests.Session,
    ids: list[int],
    layer_url: str = LAYER_URL,
    batch_size: int = PAGE_SIZE,
) -> Iterator[dict]:
    """Request the points in batches of OBJECTID, with WGS84 coordinates."""
    for start in range(0, len(ids), batch_size):
        batch = ids[start : start + batch_size]
        payload = get_json(
            session,
            f"{layer_url}/query",
            {
                "objectIds": ",".join(map(str, batch)),
                "outFields": "*",
                "returnGeometry": "true",
                "outSR": 4326,
            },
        )
        if payload.get("exceededTransferLimit"):
            raise RuntimeError("The batch exceeded maxRecordCount; lower batch_size")
        yield from payload["features"]


def domains(layer: dict) -> dict[str, dict[str, str]]:
    """Code-to-name tables for the fields with a coded-value domain."""
    tables = {}
    for field in layer["fields"]:
        domain = field.get("domain")
        if domain and domain.get("type") == "codedValue":
            tables[field["name"]] = {
                str(item["code"]): item["name"] for item in domain["codedValues"]
            }
    return tables


def _iso_date(milliseconds: int | None) -> str | None:
    if milliseconds is None:
        return None
    moment = dt.datetime.fromtimestamp(milliseconds / 1000, dt.UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def to_geojson(features: list[dict], layer: dict) -> dict:
    """GeoJSON with every attribute. Date fields become ISO 8601."""
    date_fields = {
        f["name"] for f in layer["fields"] if f["type"] == "esriFieldTypeDate"
    }
    out = []
    for feature in features:
        attributes = dict(feature["attributes"])
        for name in date_fields:
            attributes[name] = _iso_date(attributes.get(name))
        geometry = feature.get("geometry")
        out.append(
            {
                "type": "Feature",
                "geometry": (
                    {"type": "Point", "coordinates": [geometry["x"], geometry["y"]]}
                    if geometry
                    else None
                ),
                "properties": attributes,
            }
        )
    return {"type": "FeatureCollection", "features": out}


NOTE = """\
# Geological hazards of Áncash

The data come from the national inventory of geological hazards of INGEMMET,
Peru's Geological, Mining and Metallurgical Institute.

- Source:
  {layer_url}
- Layer: Peligros Geológicos (layer 0 of the SERV_PELIGROS_GEOLOGICOS service)
- Query: `where={where}`, `outFields=*`, `outSR=4326`
- Records: {rows}
- Downloaded: {taken}
- Files: `ancash_hazards.geojson` (points in WGS84 with every attribute of the
  layer) and `domains.json` (code to name for each coded field).

To download again:
`uv run --directory topics/geophysics python -m ingemmet_hazards.inventory`.
"""


def download(
    where: str = DEFAULT_WHERE,
    session: requests.Session | None = None,
    layer_url: str = LAYER_URL,
    batch_size: int = PAGE_SIZE,
) -> tuple[dict, dict[str, dict[str, str]]]:
    """Points as GeoJSON and domain tables, read from the service."""
    session = session or make_session()
    layer = fetch_layer(session, layer_url)
    ids = object_ids(session, where, layer_url)
    features = list(iter_features(session, ids, layer_url, batch_size))
    if sorted(f["attributes"]["OBJECTID"] for f in features) != ids:
        raise RuntimeError(
            f"The service listed {len(ids)} records and returned {len(features)}"
        )
    return to_geojson(features, layer), domains(layer)


def write_snapshot(
    out_dir: Path,
    where: str = DEFAULT_WHERE,
    session: requests.Session | None = None,
    layer_url: str = LAYER_URL,
) -> int:
    """Download the points and write the GeoJSON, the domains and the data note."""
    geojson, tables = download(where, session, layer_url)
    rows = len(geojson["features"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ancash_hazards.geojson").write_text(
        json.dumps(geojson, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (out_dir / "domains.json").write_text(
        json.dumps(tables, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "NOTE.md").write_text(
        NOTE.format(
            layer_url=layer_url,
            where=where,
            rows=rows,
            taken=dt.datetime.now(dt.UTC).strftime("%Y-%m-%d"),
        ),
        encoding="utf-8",
    )
    return rows


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "data" / "ancash"
    print(f"{write_snapshot(target)} records in {target}")
