```python hidden
import tempfile
import warnings
from pathlib import Path

import numpy as np
from obspy import UTCDateTime, read
from obspy.taup import TauPyModel
from quire import md, table
from quire import plot as P

from acquisition import fdsn

DATA = Path(__file__).resolve().parent / "data"
ORIGIN = fdsn.EVENT["origin"]

# The page builds offline: `client` serves the data/fdsn/ copy with the same
# interface as Client("EARTHSCOPE").
client = fdsn.ArchiveClient(DATA / "fdsn")

# ObsPy warns that the SAC delta is rounded to microseconds.
warnings.filterwarnings("ignore", message="Sample spacing read from SAC file")
```

# Downloading seismic records

Teleseismic body-wave analysis starts with two things per station: the recorded
waveform and the metadata that interpret it. This article fetches both for the
Pisco earthquake of 15 August 2007 (Mw 8.0) and writes the records as SAC files.
[Processing SAC records with ObsPy](../sac-processing/) processes them.

This used to take another tool chain. A script requested miniSEED and XML from
the IRIS HTTP APIs, the Java program `stationxml-seed-converter` wrote a
dataless SEED, and `rdseed` converted it to SAC. That chain is gone: `rdseed`
lost support in 2018 and its licence forbids redistribution, SAC is distributed
only on request, and the Wilber 3 portal stopped offering SAC downloads in 2021.
The current path is shorter: the FDSN web services and ObsPy do everything in
Python.

## The FDSN web services

The FDSN (International Federation of Digital Seismograph Networks) defines web
services that seismic data centres implement. Two are enough for acquisition:

- `station` returns station metadata as StationXML: coordinates, equipment and
  the full instrument response.
- `dataselect` returns waveforms as miniSEED.

`obspy.clients.fdsn.Client` talks to both. `Client("EARTHSCOPE")` points at the
EarthScope data centre, the former IRIS DMC.

This page runs offline. It reads a copy stored in `data/fdsn/` through a local
client with the same interface, so the calls below are the ones a live
`Client("EARTHSCOPE")` would make. To download the copy again:

```sh
uv run --directory topics/geophysics python -m acquisition.fdsn
```

## The earthquake and the stations

```python hidden
md(
    f"""
    The hypocentre is the one in the SAC headers of `data/sac/`: origin
    {ORIGIN.strftime("%Y-%m-%d %H:%M:%S")} UTC, latitude
    {fdsn.EVENT["evla"]}°, longitude {fdsn.EVENT["evlo"]}°, depth
    {fdsn.EVENT["evdp"]:g} km. The stations belong to the G (GEOSCOPE), II and
    IU (Global Seismograph Network) and GE (GEOFON) networks, between 30° and
    90° of epicentral distance. That is the teleseismic window, where the P
    wave crosses the mantle without touching the core. The channel is BHZ, the
    vertical broadband component sampled at about 20 samples per second.
    """
)
```

```python
inventory = client.get_stations(
    network=fdsn.NETWORKS,
    station=",".join(fdsn.STATIONS),
    location="00",
    channel="BHZ",
    starttime=ORIGIN,
    endtime=ORIGIN + 1,
    level="response",
)
```

`get_stations` requests the StationXML of the set's thirty channels: networks
`"G,GE,II,IU"` and the stations in `fdsn.STATIONS`, the same ones `data/sac/`
holds. Network and station accept comma-separated lists. `location` is the
channel's location code, because a station can have several sensors at different
spots on its site. `channel` is the SEED channel code. The time window limits
the query to the epochs in which the channel was recording. `level="response"`
downloads the full instrument response: the sensitivity and the poles and zeros
that describe the sensor. `level="channel"` would be enough for the coordinates.

```python hidden
table(
    ["station", "latitude (°)", "longitude (°)", "elevation (m)", "sensor"],
    [
        [
            f"{net.code}.{sta.code}",
            f"{ch.latitude}",
            f"{ch.longitude}",
            f"{ch.elevation:g}",
            ch.sensor.description,
        ]
        for net in inventory
        for sta in net
        for ch in sta.channels
    ],
)
```

## The waveforms

Each download window is centred on the theoretical P arrival in the iasp91
model. It runs from one minute before to twelve minutes after, which covers the
P wave and its coda, the part body-wave analysis uses.

```python
model = TauPyModel("iasp91")


def p_window(gcarc):
    p = model.get_travel_times(
        source_depth_in_km=fdsn.EVENT["evdp"],
        distance_in_degree=gcarc,
        phase_list=["P"],
    )[0].time
    return ORIGIN + p - 60, ORIGIN + p + 720
```

```python
start, end = p_window(56.0)
tr = client.get_waveforms("IU", "TUC", "00", "BHZ", start, end)[0]
tr
```

`get_waveforms` requests one channel by network, station, location and SEED code
over the interval `[start, end]`, and returns a `Stream` of traces. The download
for all thirty stations repeats the call for each inventory channel:

```python
traces = fdsn.download_traces(client, inventory)
```

A network does not always live in the data centre that answers the query.
EarthScope holds the metadata of GE.SFJD but not its 2007 traces, which the
GEOFON data centre serves. `download_traces` accepts one client per network
(`by_network`) to request them there. The `data/fdsn/` copy was fetched that
way.

The record section below sorts the traces by distance, normalises each by its
maximum and measures time from the earthquake's origin. The waveforms are in
digitiser counts, with the instrument response still in them.

```python hidden
section = []
for tr in traces:
    ch = inventory.select(network=tr.stats.network, station=tr.stats.station)[0][0][0]
    gcarc, az, baz, _dist = fdsn.distance(ch)
    section.append((gcarc, tr))
section.sort(key=lambda pair: pair[0])
ts, ys, gs = [], [], []
for i, (gcarc, tr) in enumerate(section):
    t = tr.times() + float(tr.stats.starttime - ORIGIN)
    ts.append(t)
    ys.append(i + 0.45 * tr.data / abs(tr.data).max())
    gs.append(np.full(t.size, i))
P.figure(
    P.line(
        x=np.concatenate(ts),
        y=np.concatenate(ys),
        z=np.concatenate(gs),
        stroke="currentColor",
        strokeWidth=0.6,
        tip=False,
    ),
    P.text(
        x=[0] * len(section),
        y=list(range(len(section))),
        text=[f"{tr.id} {gcarc:.1f}°" for gcarc, tr in section],
        textAnchor="start",
        dx=6,
        fontSize=11,
    ),
    title="Pisco 2007, BHZ, sorted by distance",
    x={"label": "time since origin (s)", "domain": [250, 1600]},
    y={"axis": None, "domain": [-1, len(section)]},
    grid=True,
    height=600,
    digits=4,
)
```

## From miniSEED to SAC

SAC is the format of the Seismic Analysis Code software: a fixed binary header
followed by the time series. The miniSEED already carries the series and its
sampling rate. The StationXML supplies the sensor position and sensitivity, and
the event supplies the hypocentre and origin time. `tr.write` with
`format="SAC"` writes the file once `tr.stats.sac` is filled.

```python
def write_sac(tr, channel, target):
    gcarc, az, baz, dist = fdsn.distance(channel)
    tr.stats.sac = {
        # The station, from the StationXML.
        "stla": channel.latitude,
        "stlo": channel.longitude,
        "stel": channel.elevation,
        "stdp": channel.depth,
        "cmpaz": channel.azimuth,
        "cmpinc": channel.dip,
        "kinst": channel.sensor.description,
        "scale": channel.response.instrument_sensitivity.value,
        # The event.
        "evla": fdsn.EVENT["evla"],
        "evlo": fdsn.EVENT["evlo"],
        "evdp": fdsn.EVENT["evdp"],
        "kevnm": fdsn.EVENT["name"],
        "o": float(ORIGIN - tr.stats.starttime),
        # Distance and azimuths, computed.
        "gcarc": gcarc,
        "az": az,
        "baz": baz,
        "dist": dist,
    }
    path = target / f"{tr.id}.{tr.stats.starttime.strftime('%Y.%j.%H%M%S')}.SAC"
    tr.write(str(path), format="SAC")
    return path


output = Path(tempfile.mkdtemp())
written = [
    write_sac(
        tr,
        inventory.select(network=tr.stats.network, station=tr.stats.station)[0][0][0],
        output,
    )
    for tr in traces
]
```

Three fields need a note:

- `o` is the event's origin time, in seconds from the file's reference time.
  With it, the series' time can be expressed from the earthquake's origin, as in
  the figure above.
- `scale` is the instrument sensitivity, in counts per physical unit. The series
  stays in counts: removing the response needs the poles and zeros of the
  StationXML, which the SAC file does not store.
- `kinst` names the instrument. The header truncates it to eight characters.

```python hidden
records = [read(p)[0] for p in written]
table(
    ["file", "distance (°)", "o (s)", "evdp (km)", "scale", "kinst"],
    [
        [
            p.name,
            f"{tr.stats.sac['gcarc']:.2f}",
            f"{tr.stats.sac['o']:.1f}",
            f"{tr.stats.sac['evdp']:.1f}",
            f"{tr.stats.sac['scale']:.3g}",
            tr.stats.sac["kinst"],
        ]
        for p, tr in zip(written, records, strict=True)
    ],
)
```

## Check against the stored set

The BHZ files in `data/sac/` are the ones the next article processes. For
IU.TUC, the record written here and the stored one share samples and header.

```python hidden
reference = read(DATA / "sac" / "IU.TUC.00.BHZ.M.2007.227.234933.SAC")[0]
new = [tr for tr in records if tr.stats.station == "TUC"][0]
offset = round(
    float(new.stats.starttime - reference.stats.starttime)
    * reference.stats.sampling_rate
)
n = new.stats.npts
same_samples = bool(
    np.array_equal(
        reference.data[offset : offset + n].astype(np.int64),
        new.data.astype(np.int64),
    )
)
md(
    f"""
    The window downloaded here starts {offset} samples after the stored file's
    window, but the {n} samples they share
    {"match one for one" if same_samples else "differ"}
    and both headers set the same origin time
    ({ORIGIN.strftime("%H:%M:%S")} UTC). The distance is
    {new.stats.sac["gcarc"]:.2f}° against {reference.stats.sac["gcarc"]:.2f}°
    in the stored file. The old file computed it with a different geodesy, a
    difference that does not change the waveform.
    """
)
```

[Processing SAC records with ObsPy](../sac-processing/) processes the set from
here: it removes the trend, filters, picks the P wave with STA/LTA and computes
spectra.
