# Environment

The repository uses the tool versions in [`mise.toml`](../mise.toml): Bun, Node,
Python, and uv. The Python dependencies require Python 3.14. Install the tools,
then the locked Python and site dependencies:

```sh
mise install -y
mise run install
```

The remote-sensing raster article uses rasterio. Its wheel includes the runtime
libraries needed to open the committed GeoTIFF, so no system raster installation
is required. Preview the article with:

```sh
uv run --locked quire watch topics/remote-sensing/landsat_rasterio.md \
  -o site/.articles/remote-sensing/landsat-rasterio.json
```

Every article builds offline from data committed beside it. These scripts
refresh that data from external sources, and only they need a network or
credentials. The Earth Engine scripts read `EE_PROJECT` from
`topics/remote-sensing/.env`.

| Script                                                                                | Refreshes                                                                                              |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| [`prepare_landsat.py`](../topics/remote-sensing/prepare_landsat.py)                   | The Landsat clip, from Earth Engine                                                                    |
| [`prepare_earth_engine.py`](../topics/remote-sensing/prepare_earth_engine.py)         | The Earth Engine results over Peru                                                                     |
| [`gaofen1/prepare.py`](../topics/remote-sensing/gaofen1/prepare.py)                   | The GaoFen-1 clip and its Earth Engine inputs                                                          |
| [`ingemmet_hazards/inventory.py`](../topics/geophysics/ingemmet_hazards/inventory.py) | The INGEMMET hazard inventory for Áncash                                                               |
| [`acquisition/fdsn.py`](../topics/geophysics/acquisition/fdsn.py)                     | The Pisco-2007 StationXML and miniSEED, from EarthScope's FDSN services; GE waveforms come from GEOFON |

Run the remote-sensing scripts as files and the geophysics scripts as modules
from their topic:

```sh
uv run --locked python topics/remote-sensing/prepare_landsat.py
uv run --locked python topics/remote-sensing/prepare_earth_engine.py
uv run --locked python topics/remote-sensing/gaofen1/prepare.py prepare
uv run --locked --directory topics/geophysics python -m ingemmet_hazards.inventory
uv run --locked --directory topics/geophysics python -m acquisition.fdsn
```
