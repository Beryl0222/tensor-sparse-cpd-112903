from pathlib import Path
import json
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def test_exchange_bundle(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        aliases = [bundle["views"][axis][i] for axis, i in enumerate(bundle["observations"][0]["at"])]
        self.assertEqual(aliases[0], aliases[1])
        self.assertEqual(bundle["observations"][0]["value"], 0)
        self.assertNotEqual(bundle["revisions"][1]["change"]["m0"], 0)
        self.assertNotEqual(bundle["sources"][0]["columns"], bundle["sources"][1]["columns"])
        self.assertTrue(all(len(row) == len(bundle["rank_ids"]) for row in bundle["physical"].values()))

    def test_exchange_relationships(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        direction = bundle["directions"][0]
        axis_slice = next(row for row in bundle["slices"] if row["id"] == "repeat")
        self.assertEqual([bundle["views"][i][choices[0]] for i, choices in enumerate(axis_slice["select"])][:2],
                         ["Q0", "Q0"])
        self.assertEqual(direction["delta"][0][:2], ["Q0", "base"])
        self.assertEqual(bundle["revisions"][1]["physical"]["Q0"][1], bundle["physical"]["Q0"][1])
        self.assertNotEqual(bundle["revisions"][1]["physical"]["Q0"][0], bundle["physical"]["Q0"][0])
        self.assertEqual(bundle["directions"][1]["delta"][0][:2], bundle["directions"][1]["delta"][1][:2])
