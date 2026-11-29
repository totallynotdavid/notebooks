```python hidden
import warnings
from pathlib import Path

import numpy as np
from obspy import UTCDateTime, read
from obspy.signal.filter import bandpass
from obspy.signal.trigger import classic_sta_lta
from obspy.taup import TauPyModel
from quire import md, table
from quire import plot as P

# ObsPy rounds SAC's single-precision delta and warns about it.
warnings.filterwarnings("ignore", message="Sample spacing read from SAC file")

DATA = Path(__file__).resolve().parent / "data" / "sac"


def label(tr):
    return f"{tr.stats.network}.{tr.stats.station}"


def time_since_origin(tr):
    # times() counts from the start of the record; O and B are relative to the
    # same reference time.
    return tr.times() + tr.stats.sac.b - tr.stats.sac.o
```

# Processing SAC records with ObsPy

These are vertical-component (BHZ) records of the Pisco earthquake of 15 August
2007 (Mw 8.0), in SAC format. The article reads the files, removes the trend,
filters, sorts the records by distance, picks the P arrival with an STA/LTA
detector and computes spectra. Everything is computed from the files in
`data/sac/` when the page builds.

## The data

```python
# IU.TUC..._filtered.SAC is SAC output (rmean, trans, bp, int), not a raw
# record, and would repeat the station.
files = sorted(p for p in DATA.glob("*.SAC") if not p.stem.endswith("_filtered"))
traces = [read(p, format="SAC")[0] for p in files]

# The data centre wrote the event's origin time as O, in seconds from each
# file's reference time.
origins = np.array([(tr.stats.starttime + tr.stats.sac.o).timestamp for tr in traces])
main = np.abs(origins - np.median(origins)) < 60
```

```python hidden
main_origin = UTCDateTime(round(float(np.median(origins))))
other_event = [label(tr) for tr, m in zip(traces, main, strict=True) if not m]
other_origin = UTCDateTime(round(float(origins[~main][0])))
depth = {bool(m): float(tr.stats.sac.evdp) for tr, m in zip(traces, main)}
by_label = {label(tr): tr for tr in traces}
kip_g, kip_iu = by_label["G.KIP"].data, by_label["IU.KIP"].data
kip_same = kip_g.size < kip_iu.size and np.array_equal(kip_g, kip_iu[: kip_g.size])
md(
    f"""
    The article reads **{len(traces)} BHZ records**:
    {", ".join(sorted(label(tr) for tr in traces))}.

    **A different event.** The headers of {" and ".join(other_event)} set an
    origin at {other_origin.strftime("%Y-%m-%d %H:%M:%S")} UTC and a depth of
    {depth[False]:.1f} km. The other {int(main.sum())} records set
    {main_origin.strftime("%Y-%m-%d %H:%M:%S")} UTC and {depth[True]:.1f} km.
    Those two stations recorded another earthquake, not Pisco. They are picked
    all the same, but they stay out of the record section and the spectra.

    **Duplicate networks.** KIP and SFJD appear in two networks (G or GE, and
    IU) at the same location. The two SFJD records start at different times
    and their samples do not match.
    {"The samples of G.KIP are, one for one, the first samples of IU.KIP: it is the same record, cut earlier, and it gives the same pick." if kip_same else "The two KIP records also differ."}
    Each record is treated on its own.
    """
)
```

```python hidden
scales = [float(tr.stats.sac.scale) for tr in traces]
sensors = sorted({tr.stats.sac.kinst.strip().title() for tr in traces})
md(
    f"""
    ## Amplitudes in counts

    The instrument response can only be removed if it is known. The SAC
    headers carry one `SCALE` factor per record (between {min(scales):.2g} and
    {max(scales):.2g}) and an instrument name (`KINST`: {", ".join(sensors)}),
    but no poles or zeros, and the repository has no `SACPZ` or `RESP` files.
    Without them there is no transfer function to deconvolve.

    **Every amplitude in this article is in digitiser counts.** The
    instruments differ between stations, so an amplitude in counts cannot be
    compared between two stations. Waveforms, times and frequency content can.
    """
)
```

## Preprocessing and the record section

Each record is prepared in three steps. The linear trend is removed, which also
removes the mean. A cosine taper covers 5 % of each end so the filter does not
see a jump. A Butterworth bandpass from 0.01 to 0.2 Hz (periods of 5 to 100 s)
filters the record. The filter is zero-phase: it does not shift the waveform,
but it leaves energy before the arrival. P picking further down uses a different
filter, a causal one.

```python
def prepare(tr, band=(0.01, 0.2)):
    x = tr.copy()
    x.detrend("linear")
    x.taper(0.05)
    x.filter("bandpass", freqmin=band[0], freqmax=band[1], corners=5, zerophase=True)
    return x


section = sorted(
    (tr for tr, m in zip(traces, main, strict=True) if m),
    key=lambda tr: tr.stats.sac.gcarc,
)
```

The section sorts the stations by epicentral distance (the `GCARC` field) and
normalises each trace by its maximum. Time is measured from the earthquake's
origin. The figure keeps one sample every 2 s, whose Nyquist frequency is 0.25
Hz.

```python hidden
fs_section = section[0].stats.sampling_rate
impulse = np.zeros(2**16)
impulse[impulse.size // 2] = 1.0
response = bandpass(impulse, 0.01, 0.2, fs_section, corners=5, zerophase=True)
gain = np.abs(np.fft.rfft(response))
frequencies = np.fft.rfftfreq(impulse.size, 1 / fs_section)
md(
    f"""
    The zero-phase bandpass passes {np.interp(0.25, frequencies, gain):.1%} of
    the amplitude at 0.25 Hz and {np.interp(0.5, frequencies, gain):.2%} at 0.5
    Hz. What remains above 0.25 Hz aliases below that frequency in the figure.
    """
)
```

```python hidden
times, shifted, groups = [], [], []
for i, tr in enumerate(section):
    x = prepare(tr)
    step = round(2 * x.stats.sampling_rate)
    times.append(time_since_origin(x)[::step])
    shifted.append(i + 0.45 * x.data[::step] / abs(x.data).max())
    groups.append(np.full(times[-1].size, i))
start = min(t[0] for t in times)
P.figure(
    P.line(
        x=np.concatenate(times),
        y=np.concatenate(shifted),
        z=np.concatenate(groups),
        stroke="currentColor",
        strokeWidth=0.6,
        tip=False,
    ),
    P.text(
        x=[start] * len(section),
        y=list(range(len(section))),
        text=[f"{label(tr)} {tr.stats.sac.gcarc:.1f}°" for tr in section],
        textAnchor="end",
        dx=-8,
        fontSize=11,
    ),
    title="Pisco 2007, BHZ, bandpass 0.01 to 0.2 Hz, sorted by distance",
    x={"label": "time since origin (s)"},
    y={"axis": None, "domain": [-1, len(section)]},
    marginLeft=130,
    height=640,
    grid=True,
    digits=4,
)
```

## Picking the P wave with STA/LTA

The STA/LTA detector compares the energy in a short window (STA) with the energy
in a long window (LTA) that precedes it. In noise the ratio stays near 1. When a
signal arrives, the short window sees it first and the ratio rises. The arrival
is the first sample at which the ratio exceeds a threshold.

The parameters are the same for every trace:

- Filter: a causal four-pole Butterworth bandpass from 1 to 3 Hz. A zero-phase
  filter responds before the arrival and would pull the pick earlier.
- STA of 2 s, LTA of 20 s, threshold 3.
- The search starts at 40 s, twice the LTA. Before that, the LTA is not full and
  the filter transient raises false alarms.

These values were chosen by trying several combinations and are compared with
the reference below, so the agreement is not a blind test of the method.

```python
PICK_BAND = (1.0, 3.0)
STA, LTA, THRESHOLD = 2.0, 20.0, 3.0


def pick_p(tr):
    x = tr.copy()
    x.detrend("linear")
    x.filter(
        "bandpass",
        freqmin=PICK_BAND[0],
        freqmax=PICK_BAND[1],
        corners=4,
        zerophase=False,
    )
    fs = x.stats.sampling_rate
    ratio = classic_sta_lta(x.data, int(STA * fs), int(LTA * fs))
    start = int(2 * LTA * fs)
    above = np.flatnonzero(ratio[start:] > THRESHOLD)
    t = time_since_origin(x)
    pick = t[start + above[0]] if above.size else None
    return {"t": t, "signal": x.data, "ratio": ratio, "pick": pick}
```

The reference is the theoretical P time in the iasp91 model, from the distance
and depth in each header. `obspy.taup` ships the model and needs no network. SAC
headers can also hold analyst picks in the `A` and `T0` to `T9` fields.

```python
PICK_FIELDS = ("a", *(f"t{i}" for i in range(10)))
model = TauPyModel("iasp91")


def theoretical_p(tr):
    arrivals = model.get_travel_times(
        source_depth_in_km=float(tr.stats.sac.evdp),
        distance_in_degree=float(tr.stats.sac.gcarc),
        phase_list=["P"],
    )
    return arrivals[0].time


# A pick more than TOLERANCE s from the theoretical P is flagged for review.
TOLERANCE = 5.0
results = []
for tr in traces:
    picked = pick_p(tr)
    theoretical = theoretical_p(tr)
    results.append(
        {
            "trace": tr,
            "picked": picked,
            "theoretical": theoretical,
            "diff": None if picked["pick"] is None else picked["pick"] - theoretical,
            "header": {c: tr.stats.sac[c] for c in PICK_FIELDS if c in tr.stats.sac},
        }
    )
```

```python hidden
with_header = [r for r in results if r["header"]]
unpicked = [label(r["trace"]) for r in results if r["diff"] is None]
good = np.array(
    [
        r["diff"]
        for r in results
        if r["diff"] is not None and abs(r["diff"]) <= TOLERANCE
    ]
)
header = (
    f"{len(with_header)} records have an analyst pick in the header."
    if with_header
    else "No record has an analyst pick in the header, so the reference is"
    " only the theoretical time."
)
picked_text = (
    f"The detector picks all {len(results)} records."
    if not unpicked
    else f"The detector does not pick {', '.join(unpicked)}."
)
md(
    f"""
    ### Result

    {header} {picked_text} {len(good)} picks fall within {TOLERANCE:g} s of
    the theoretical P wave, with a median of {np.median(good):+.1f} s. The
    detector is late because the STA window has to fill with signal, and the
    teleseismic P wave starts gradually. The other
    {len(results) - len(good) - len(unpicked)} are flagged "review". Times
    are measured from each record's earthquake origin.
    """
)
```

```python hidden
def status(r):
    if r["diff"] is None:
        return "no pick"
    return "review" if abs(r["diff"]) > TOLERANCE else "ok"


table(
    [
        "station",
        "distance (°)",
        "theoretical P (s)",
        "STA/LTA P (s)",
        "difference (s)",
        "status",
    ],
    [
        [
            label(r["trace"]) + ("" if m else " (other event)"),
            f"{r['trace'].stats.sac.gcarc:.1f}",
            f"{r['theoretical']:.1f}",
            "" if r["diff"] is None else f"{r['picked']['pick']:.1f}",
            "" if r["diff"] is None else f"{r['diff']:+.1f}",
            status(r),
        ]
        for r, m in zip(results, main, strict=True)
    ],
)
```

```python hidden
def points(name, include):
    chosen = [
        r
        for r, m in zip(results, main, strict=True)
        if r["diff"] is not None and include(r, m)
    ]
    return P.dot(
        x=[r["trace"].stats.sac.gcarc for r in chosen],
        y=[r["diff"] for r in chosen],
        title=[label(r["trace"]) for r in chosen],
        series=name,
        r=4,
    )


P.figure(
    P.rectY(
        [0],
        x1=25,
        x2=95,
        y1=-TOLERANCE,
        y2=TOLERANCE,
        fill="currentColor",
        fillOpacity=0.08,
    ),
    P.ruleY([0], strokeOpacity=0.5),
    points("Pisco, ok", lambda r, m: m and status(r) == "ok"),
    points("Pisco, review", lambda r, m: m and status(r) == "review"),
    points("other event", lambda r, m: not m),
    title=f"STA/LTA pick minus theoretical P; the band marks ±{TOLERANCE:g} s",
    x={"label": "epicentral distance (°)", "domain": [25, 95]},
    y={"label": "difference (s)", "nice": True},
    grid=True,
)
```

### Where the detector fails

```python hidden
by_name = {label(r["trace"]): r for r in results}


def window(name):
    r = by_name[name]
    p = r["picked"]
    m = (p["t"] > r["theoretical"] - 60) & (p["t"] < r["theoretical"] + 70)
    marks = [P.ruleX([r["theoretical"]], series="theoretical P (iasp91)")]
    if p["pick"] is not None:
        marks.append(P.ruleX([p["pick"]], series="STA/LTA pick"))
    signal = P.figure(
        P.line(x=p["t"][m], y=p["signal"][m], stroke="currentColor", strokeWidth=0.6),
        *marks,
        title=f"{name}, 1 to 3 Hz filter",
        x={"label": "time since origin (s)"},
        y={"label": "counts"},
        height=220,
        digits=4,
    )
    ratio = P.figure(
        P.line(x=p["t"][m], y=p["ratio"][m], stroke="currentColor"),
        P.ruleY([THRESHOLD], strokeDasharray="4 3"),
        *marks,
        title=f"{name}, STA/LTA ({STA:g} s / {LTA:g} s), threshold {THRESHOLD:g}",
        x={"label": "time since origin (s)"},
        y={"label": "STA/LTA"},
        height=220,
        digits=4,
    )
    return signal, ratio


tuc, kip = window("IU.TUC"), window("G.KIP")
P.grid(tuc[0], kip[0])
```

```python hidden
P.grid(tuc[1], kip[1])
```

```python hidden
diff = {name: r["diff"] for name, r in by_name.items()}
md(
    f"""
    On the left is a case that works. IU.TUC has very low noise at 1 to 3 Hz,
    the signal clearly exceeds it, and the ratio jumps far above the threshold
    within a few seconds. The picks flagged "review" are of three kinds:

    - **G.KIP, IU.KIP and G.TAOE** ({diff["G.KIP"]:+.1f}, {diff["IU.KIP"]:+.1f}
      and {diff["G.TAOE"]:+.1f} s). The noise at 1 to 3 Hz is comparable with
      the P-wave signal and the ratio never rises clearly, as in G.KIP on the
      right. The pick is the first fluctuation above the threshold, not the
      arrival. These stations need another frequency band or a per-station
      threshold.
    - **IU.PMSA** ({diff["IU.PMSA"]:+.1f} s). A noise pulse before the P wave
      crosses the threshold: a false alarm.
    - **IU.POHA** ({diff["IU.POHA"]:+.1f} s). The P wave is emergent: it starts
      with a small amplitude that grows slowly, and the ratio crosses the
      threshold after the real arrival.

    A detector with fixed parameters for {len(results)} records with such
    different noise and distance does not always give the same quality. That
    is why the table flags the picks to review by hand.
    """
)
```

## Amplitude spectra

Three stations at different distances are compared. Each gets a signal window,
from 5 s before the STA/LTA pick to 115 s after it, and a noise window, the
first 40 s of the record, which precede the P wave. Each window is detrended,
multiplied by a Hann window and Fourier transformed. To compare windows of
different length, the spectrum is expressed as an amplitude density, in counts
per square root of hertz.

```python
def amplitude_density(x, dt):
    n = np.arange(x.size)
    x = x - np.polyval(np.polyfit(n, x, 1), n)
    w = np.hanning(x.size)
    spectrum = np.fft.rfft(x * w)
    f = np.fft.rfftfreq(x.size, dt)
    return f[1:], np.abs(spectrum[1:]) * np.sqrt(2 * dt / (x.size * np.mean(w**2)))
```

```python hidden
def spectra(name):
    r = by_name[name]
    tr = r["trace"]
    fs = tr.stats.sampling_rate
    i0 = int((r["picked"]["pick"] - tr.stats.sac.b + tr.stats.sac.o - 5) * fs)
    curves = {
        "signal (P + 115 s)": tr.data[i0 : i0 + int(120 * fs)].astype(float),
        "noise (first 40 s)": tr.data[: int(40 * fs)].astype(float),
    }
    marks = []
    for series, x in curves.items():
        f, a = amplitude_density(x, tr.stats.delta)
        # About 200 log-spaced points are enough for the plot.
        inside = np.flatnonzero((f >= 0.01) & (f <= 5))
        idx = np.unique(
            np.geomspace(inside[0] + 1, inside[-1] + 1, 200).astype(int) - 1
        )
        marks.append(P.line(x=f[idx], y=a[idx], series=series))
    return P.figure(
        *marks,
        title=f"{name}, {tr.stats.sac.gcarc:.1f}°",
        x={"type": "log", "label": "frequency (Hz)", "domain": [0.01, 5]},
        y={"type": "log", "label": "counts/√Hz"},
        grid=True,
        height=300,
        digits=3,
    )


P.grid(*(spectra(n) for n in ["G.MPG", "IU.TUC", "IU.TSUM"]))
```

```python hidden
def median_in(f, a, f0, f1):
    return float(np.median(a[(f >= f0) & (f <= f1)]))


def bands(name):
    r = by_name[name]
    tr = r["trace"]
    fs = tr.stats.sampling_rate
    i0 = int((r["picked"]["pick"] - tr.stats.sac.b + tr.stats.sac.o - 5) * fs)
    fs_, s = amplitude_density(
        tr.data[i0 : i0 + int(120 * fs)].astype(float), tr.stats.delta
    )
    fr, n = amplitude_density(tr.data[: int(40 * fs)].astype(float), tr.stats.delta)
    snr = {
        b: median_in(fs_, s, *b) / median_in(fr, n, *b)
        for b in [(0.1, 1.0), (1.0, 3.0), (3.0, 5.0)]
    }
    return median_in(fs_, s, 0.08, 0.12) / median_in(fs_, s, 1.8, 2.2), snr


SPECTRAL = ["G.MPG", "IU.TUC", "IU.TSUM"]
falloff, snr = zip(*(bands(n) for n in SPECTRAL))


def span(values, spec):
    return f"{format(min(values), spec)} to {format(max(values), spec)}"


md(
    f"""
    The signal's amplitude density near 0.1 Hz is {span(falloff, ".0f")}
    times its density at 2 Hz. The spectrum is in counts, with the instrument
    response still in it, so that falloff mixes the source, the attenuation
    along the path and the sensor. The median signal-to-noise ratio is
    {span([s[0.1, 1.0] for s in snr], ".0f")} between 0.1 and 1 Hz,
    {span([s[1.0, 3.0] for s in snr], ".0f")} in the detector's 1 to 3 Hz band
    and {span([s[3.0, 5.0] for s in snr], ".1f")} between 3 and 5 Hz. The
    noise window lasts 40 s, so it gives no information below
    {1 / 40:.3f} Hz.
    """
)
```

Absolute heights cannot be compared between stations: the instruments have
different sensitivities and the spectrum is in counts.
