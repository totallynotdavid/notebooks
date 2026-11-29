# Geological hazards of Áncash

The data come from the national inventory of geological hazards of INGEMMET,
Peru's Geological, Mining and Metallurgical Institute.

- Source:
  https://geocatmin.ingemmet.gob.pe/arcgis/rest/services/SERV_PELIGROS_GEOLOGICOS/MapServer/0
- Layer: Peligros Geológicos (layer 0 of the SERV_PELIGROS_GEOLOGICOS service)
- Query: `where=NM_DPTO='Ancash'`, `outFields=*`, `outSR=4326`
- Records: 1648
- Downloaded: 2026-10-22
- Files: `ancash_hazards.geojson` (points in WGS84 with every attribute of the
  layer) and `domains.json` (code to name for each coded field).

To download again:
`uv run --directory topics/geophysics python -m ingemmet_hazards.inventory`.
