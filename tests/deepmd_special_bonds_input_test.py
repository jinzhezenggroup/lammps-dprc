#!/usr/bin/env python3
"""Guard the rendered inputs for the DeePMD special_bonds invariance regression."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_lammps_deepmd_special_bonds",
    ROOT / "tests/run_lammps_deepmd_special_bonds.py",
)
assert SPEC is not None and SPEC.loader is not None
SPECIAL_BONDS = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SPECIAL_BONDS
SPEC.loader.exec_module(SPECIAL_BONDS)


class DeepMDSpecialBondsInputTest(unittest.TestCase):
    def test_modes_cover_unbonded_recovery_and_kspace_deduplication(self) -> None:
        paths = (
            Path("/runtime/dprcplugin.so"),
            Path("/runtime/model.pt2"),
            Path("/runtime/system.data"),
            Path("/runtime/result.txt"),
        )
        unbonded = SPECIAL_BONDS.render_input("unbonded", *paths)
        self.assertIn("bond_style none", unbonded)
        self.assertIn("special_bonds lj/coul 1.0 1.0 1.0", unbonded)
        self.assertNotIn("kspace_style", unbonded)

        no_ks = SPECIAL_BONDS.render_input("bonded_no_kspace", *paths)
        self.assertIn("bond_style zero", no_ks)
        self.assertIn("special_bonds amber", no_ks)
        self.assertNotIn("kspace_style", no_ks)

        ks = SPECIAL_BONDS.render_input("bonded_kspace_overlay", *paths)
        self.assertIn("bond_style zero", ks)
        self.assertIn("special_bonds amber", ks)
        self.assertIn("pair_style hybrid/overlay coul/long 8.0 dprc/deepmd/batch", ks)
        self.assertIn("kspace_style pppm 1.0e-5", ks)

    def test_bonded_data_contains_qm_qm_and_qm_mm_links(self) -> None:
        unbonded_data = SPECIAL_BONDS.render_data(with_bonds=False)
        bonded_data = SPECIAL_BONDS.render_data(with_bonds=True)
        self.assertIn("0 bonds", unbonded_data)
        self.assertIn("4 bonds", bonded_data)
        self.assertIn("3 1 1 4", bonded_data)
        self.assertIn("4 1 4 5", bonded_data)


if __name__ == "__main__":
    unittest.main()
