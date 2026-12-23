"""Validate the scenarios shipped with the notebook."""

import gzip
import hashlib
import unittest
from pathlib import Path

from cityflow.scenario import read_json

ROOT = Path(__file__).resolve().parents[1]


class ScenarioTests(unittest.TestCase):
    def test_bundled_scenarios(self):
        for label in ("tiny", "islamabad"):
            with self.subTest(label=label):
                directory = ROOT / "data" / label
                network = read_json(directory / "network.json")
                nodes, roads = network["nodes"], network["edges"]
                self.assertTrue(any(node["signal"] for node in nodes))
                self.assertEqual(len(roads), len({road["id"] for road in roads}))
                for road in roads:
                    self.assertGreater(road["slots"], 0)
                    self.assertGreater(road["cost"], 0)
                    self.assertGreaterEqual(len(road["shape"]), 2)
                    for successor in road["next"]:
                        self.assertEqual(road["to"], roads[successor]["from"])
                normal = read_json(directory / "normal.json")
                peak = read_json(directory / "peak.json")
                closure = read_json(directory / "closure.json")
                self.assertEqual(peak["demand"], closure["demand"])
                self.assertGreater(len(peak["demand"]), len(normal["demand"]))
                start, end = closure["closures"]
                self.assertEqual(start[1:], [end[1], 1])
                self.assertEqual(end[2], 0)
                self.assertTrue(0 < start[0] < end[0] < closure["ticks"])
                self.assertTrue(any(start[1] in route[1:-1] for _, route in closure["demand"]))
                for scenario in (normal, peak, closure):
                    for depart, route in scenario["demand"]:
                        self.assertTrue(0 <= depart < scenario["ticks"])
                        self.assertTrue(route)
                        self.assertTrue(all(b in roads[a]["next"] for a, b in zip(route, route[1:])))

    def test_islamabad_osm_digest(self):
        directory = ROOT / "data/islamabad"
        provenance = read_json(directory / "provenance.json")
        with gzip.open(directory / "islamabad.osm.xml.gz", "rb") as source:
            digest = hashlib.sha256(source.read()).hexdigest()
        self.assertEqual(digest, provenance["osm_sha256"])
        self.assertTrue(provenance["synthetic_demand"])
