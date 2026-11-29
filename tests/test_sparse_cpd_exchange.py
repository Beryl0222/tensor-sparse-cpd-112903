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
