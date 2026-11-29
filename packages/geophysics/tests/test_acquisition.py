"""Run the FDSN acquisition article and check the records it writes."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
from obspy import read
from quire import article_namespace

PACKAGE = Path(__file__).resolve().parents[1]


class AcquisitionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.defs = article_namespace(PACKAGE / "fdsn_acquisition.md", use_cache=False)

    def test_writes_one_sac_per_station(self):
        written = self.defs["written"]
        expected = {
            name.name.removesuffix(".SAC").rsplit(".", 4)[0]
            for name in (PACKAGE / "data" / "sac").iterdir()
            if "filtered" not in name.name
        }
        for p in written:
            self.assertTrue(p.exists(), p)
        self.assertEqual(expected, {Path(p).stem.rsplit(".", 3)[0] for p in written})

    def test_sac_headers_carry_event_and_distance(self):
        for tr in self.defs["records"]:
            sac = tr.stats.sac
            self.assertEqual(tr.stats.channel, "BHZ")
            self.assertEqual(sac["evdp"], 41.2)
            self.assertTrue(30.0 <= sac["gcarc"] <= 90.0, tr.id)
            # A negative o means the trace starts after the origin time.
            self.assertLess(sac["o"], 0)
            self.assertGreater(sac["scale"], 0)

    def test_tuc_reproduces_the_stored_record(self):
        records = {tr.stats.station: tr for tr in self.defs["records"]}
        reference = read(
            PACKAGE / "data" / "sac" / "IU.TUC.00.BHZ.M.2007.227.234933.SAC"
        )[0]
        new = records["TUC"]
        offset = round(
            float(new.stats.starttime - reference.stats.starttime)
            * reference.stats.sampling_rate
        )
        n = new.stats.npts
        np.testing.assert_array_equal(reference.data[offset : offset + n], new.data)
        # The absolute origin (start + o) is the same instant in both.
        reference_origin = reference.stats.starttime + reference.stats.sac["o"]
        new_origin = new.stats.starttime + new.stats.sac["o"]
        self.assertAlmostEqual(float(reference_origin), float(new_origin), places=2)
