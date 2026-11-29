# FDSN data for the 2007 Pisco earthquake

StationXML metadata and miniSEED traces for the stations of the `data/sac/` set,
channel BHZ, downloaded from the FDSN web services: EarthScope
(`https://service.iris.edu`) for the metadata and the G, II and IU traces, and
the GEOFON data centre (`geofon.gfz.de`) for the GE trace. Each trace runs from
one minute before to twelve minutes after the theoretical P arrival in iasp91.

- Stations: ANMO, ASCN, BBSR, BORG, COR, DWPF, EFI, KIP, MBO, MPG, PAB, PFO,
  PMSA, POHA, PTCN, QSPA, RPN, RSSD, SBA, SFJD, SJG, SUR, TAM, TAOE, TSUM, TUC,
  WCI, XMAS
- Downloaded: 2026-11-25
- Files: `stations.xml` (metadata with the instrument response) and one
  `*.mseed` per station (waveforms in miniSEED).

To download again:
`uv run --directory topics/geophysics python -m acquisition.fdsn`.
