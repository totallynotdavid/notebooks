"""Download miniSEED traces and StationXML metadata for the 2007 Pisco earthquake.

The FDSN web services serve a data centre's archive: `station` returns station
metadata as StationXML and `dataselect` returns waveforms as miniSEED.
`obspy.clients.fdsn` talks to both. This module refreshes the copy in
`data/fdsn/` that the article reads offline.
"""

from __future__ import annotations

import datetime as dt
import itertools
from pathlib import Path

from obspy import Inventory, Stream, UTCDateTime, read, read_inventory
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, locations2degrees
from obspy.taup import TauPyModel

# The Pisco hypocentre, as the headers in data/sac/ carry it.
EVENT = {
    "origin": UTCDateTime("2007-08-15T23:40:58"),
    "evla": -13.3836,
    "evlo": -76.5555,
    "evdp": 41.2,
    "name": "Near Coast Of Peru",
}
# The stations of the data/sac/ set, in catalogue order.
NETWORKS = "G,GE,II,IU"
CHANNEL = "BHZ"
STATIONS = (
    "KIP,MBO,MPG,TAM,TAOE",
    "SFJD",
    "ASCN,BORG,EFI,PFO,RPN,SUR",
    "ANMO,BBSR,COR,DWPF,KIP,PAB,PMSA,POHA,PTCN,QSPA,RSSD,SBA,SFJD,SJG,TSUM,TUC,WCI,XMAS",
)
STATIONS = tuple(",".join(STATIONS).split(","))
# A network's traces come from the data centre that operates it; the rest come
# from EarthScope.
DATA_CENTRES = {"GE": "GEOFON"}
WINDOW = (-60.0, 720.0)

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "fdsn"

NOTE = """\
# FDSN data for the 2007 Pisco earthquake

StationXML metadata and miniSEED traces for the stations of the `data/sac/`
set, channel BHZ, downloaded from the FDSN web services: EarthScope
(`https://service.iris.edu`) for the metadata and the G, II and IU traces, and
the GEOFON data centre (`geofon.gfz.de`) for the GE trace. Each trace runs
from one minute before to twelve minutes after the theoretical P arrival in
iasp91.

- Stations: {stations}
- Downloaded: {date}
- Files: `stations.xml` (metadata with the instrument response) and one
  `*.mseed` per station (waveforms in miniSEED).

To download again:
`uv run --directory topics/geophysics python -m acquisition.fdsn`.
"""


def create_client(data_centre: str = "EARTHSCOPE") -> Client:
    """FDSN client for one data centre. EarthScope is the former IRIS DMC."""
    return Client(data_centre)


def clients_by_network() -> dict:
    """One client per data centre, keyed by network."""
    return {
        network: create_client(centre)
        for network, centre in {
            **{n: "EARTHSCOPE" for n in NETWORKS.split(",")},
            **DATA_CENTRES,
        }.items()
    }


def distance(channel) -> tuple[float, float, float, float]:
    """Epicentral distance, azimuth, back azimuth and distance in km."""
    dist_m, az, baz = gps2dist_azimuth(
        EVENT["evla"], EVENT["evlo"], channel.latitude, channel.longitude
    )
    gcarc = locations2degrees(
        EVENT["evla"], EVENT["evlo"], channel.latitude, channel.longitude
    )
    return gcarc, az, baz, dist_m / 1000


def p_window(gcarc: float, model: TauPyModel) -> tuple[UTCDateTime, UTCDateTime]:
    """Interval around the theoretical P arrival in iasp91."""
    p = model.get_travel_times(
        source_depth_in_km=EVENT["evdp"],
        distance_in_degree=gcarc,
        phase_list=["P"],
    )[0].time
    start = EVENT["origin"] + p + WINDOW[0]
    return start, start + WINDOW[1] - WINDOW[0]


def download_metadata(client, stations=STATIONS) -> Inventory:
    """StationXML for the stations, with their instrument response."""
    return client.get_stations(
        network=NETWORKS,
        station=",".join(stations),
        location="00",
        channel=CHANNEL,
        starttime=EVENT["origin"],
        endtime=EVENT["origin"] + 1,
        level="response",
    )


def download_traces(client, inventory: Inventory, by_network=None) -> Stream:
    """One miniSEED trace per inventory channel, in its P window."""
    model = TauPyModel("iasp91")
    traces = Stream()
    for network in inventory:
        for station in network:
            for channel in station:
                start, end = p_window(distance(channel)[0], model)
                traces += (
                    (by_network or {})
                    .get(network.code, client)
                    .get_waveforms(
                        network.code,
                        station.code,
                        channel.location_code,
                        channel.code,
                        start,
                        end,
                    )
                )
    # miniSEED stores gaps as separate segments; merging masks them so no
    # samples are invented.
    traces.merge()
    return traces


def write_sac(tr, channel, target: Path) -> Path:
    """Write the trace as SAC with event and station headers."""
    gcarc, az, baz, dist = distance(channel)
    tr.stats.sac = {
        "stla": channel.latitude,
        "stlo": channel.longitude,
        "stel": channel.elevation,
        "stdp": channel.depth,
        "cmpaz": channel.azimuth,
        "cmpinc": channel.dip,
        "evla": EVENT["evla"],
        "evlo": EVENT["evlo"],
        "evdp": EVENT["evdp"],
        "kevnm": EVENT["name"],
        "o": float(EVENT["origin"] - tr.stats.starttime),
        "gcarc": gcarc,
        "az": az,
        "baz": baz,
        "dist": dist,
        "kinst": channel.sensor.description,
        "scale": channel.response.instrument_sensitivity.value,
    }
    path = target / f"{tr.id}.{tr.stats.starttime.strftime('%Y.%j.%H%M%S')}.SAC"
    tr.write(str(path), format="SAC")
    return path


class ArchiveClient:
    """Local FDSN client that serves the `data/fdsn/` copy with the same API.

    The article builds offline, so its cells call this client instead of
    `Client("EARTHSCOPE")` with the same arguments.
    """

    def __init__(self, directory: Path = DATA_DIR):
        self._traces = read(str(directory / "*.mseed"))
        self._inventory = read_inventory(str(directory / "stations.xml"))

    def get_stations(self, starttime=None, endtime=None, **selection):
        selection.pop("level", None)
        inventory = Inventory(networks=[], source=self._inventory.source)
        for sel in _expand(selection):
            inventory += self._inventory.select(
                starttime=starttime, endtime=endtime, **sel
            )
        return inventory

    def get_waveforms(self, network, station, location, channel, starttime, endtime):
        traces = Stream()
        for sel in _expand(
            {
                "network": network,
                "station": station,
                "location": location,
                "channel": channel,
            }
        ):
            traces += self._traces.select(**sel)
        return traces.slice(starttime, endtime)


def _expand(selection: dict) -> list[dict]:
    """Turn comma-separated lists into one selection per combination.

    The FDSN services accept `network="IU,G"`; `select` does not, so each
    combination is queried on its own.
    """
    keys = list(selection)
    parts = [str(selection[k]).split(",") for k in keys]
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*parts)]


def write_snapshot(client, out_dir: Path, by_network=None) -> int:
    """Download the article's copy: the stations XML and one mseed per trace."""
    inventory = download_metadata(client)
    traces = download_traces(client, inventory, by_network)
    out_dir.mkdir(parents=True, exist_ok=True)
    inventory.write(str(out_dir / "stations.xml"), format="STATIONXML")
    for tr in traces:
        tr.write(str(out_dir / f"{tr.id}.mseed"), format="MSEED")
    (out_dir / "NOTE.md").write_text(
        NOTE.format(
            stations=", ".join(sorted({tr.stats.station for tr in traces})),
            date=dt.datetime.now(dt.UTC).strftime("%Y-%m-%d"),
        ),
        encoding="utf-8",
    )
    return len(traces)


if __name__ == "__main__":
    client = create_client()
    by_network = {
        network: create_client(centre) for network, centre in DATA_CENTRES.items()
    }
    print(f"{write_snapshot(client, DATA_DIR, by_network)} traces in {DATA_DIR}")
