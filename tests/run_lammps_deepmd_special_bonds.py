#!/usr/bin/env python3
"""Prove that compact DeePMD graphs are invariant to LAMMPS special_bonds.

Covalent QM/MM systems carry 1-2 and 1-3 bonds inside the QM region and across
the QM/MM boundary under ``special_bonds amber`` (zero 1-2 and 1-3 weights).
Depending on whether long-range KSpace is active, LAMMPS either omits those
pairs from ``list->firstneigh`` (standalone ``dprc/deepmd/batch``) or retains
them with ``SBBITS`` tags (``hybrid/overlay`` with ``coul/long`` + ``pppm``).

This regression evaluates the same five-atom geometry in three modes using
zero-force ``bond_style zero`` and zero atomic charges so classical bonded and
Coulomb terms vanish identically:
  1. ``unbonded``: reference graph without bonds or special_bonds exclusions.
  2. ``bonded_no_kspace``: covalent QM--QM and QM--MM bonds with
     ``special_bonds amber`` and standalone ``dprc/deepmd/batch`` (tests
     recovery of pairs omitted from ``firstneigh``).
  3. ``bonded_kspace_overlay``: the same bonds and ``special_bonds amber``
     under ``hybrid/overlay coul/long`` + ``kspace_style pppm`` (tests
     deduplication when ``firstneigh`` retains ``SBBITS``-tagged pairs).

All three modes must agree on total energy and per-atom forces.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path


ENERGY_TOLERANCE = 1.0e-5  # kcal/mol
FORCE_TOLERANCE = 1.0e-4  # kcal/mol/Angstrom
ATOM_COUNT = 5


def sha256(path: Path) -> str:
    """Return a stable SHA-256 digest for one runtime artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_lammps_token(path: Path) -> str:
    """Reject paths containing whitespace because LAMMPS tokens are unquoted."""
    resolved = str(path.resolve())
    if any(character.isspace() for character in resolved):
        raise ValueError(f"LAMMPS runtime path contains whitespace: {resolved}")
    return resolved


def render_data(with_bonds: bool) -> str:
    """Return a 5-atom ``atom_style full`` data file with optional covalent links.

    Atoms 1..3 form the QM center group, atom 4 is the covalently linked MM
    host (1-2 to atom 1; 1-3 to atoms 2 and 3), and atom 5 is an MM neighbor
    bonded to atom 4 (1-3 to atom 1; 1-4 to atoms 2 and 3). All coordinates are
    placed within the 3.0 A environment cutoff of the QM center group and all
    charges are zero so ``coul/long`` + ``pppm`` contributes strictly zero.
    """
    bond_header = "4 bonds\n1 bond types\n" if with_bonds else "0 bonds\n0 bond types\n"
    bond_section = (
        "\nBonds\n\n"
        "1 1 1 2\n"
        "2 1 1 3\n"
        "3 1 1 4\n"
        "4 1 4 5\n"
        if with_bonds
        else ""
    )
    return (
        "LAMMPS data file for DeePMD special_bonds graph invariance regression\n\n"
        f"{ATOM_COUNT} atoms\n"
        "2 atom types\n"
        f"{bond_header}\n"
        "0.0 20.0 xlo xhi\n"
        "0.0 20.0 ylo yhi\n"
        "0.0 20.0 zlo zhi\n\n"
        "Masses\n\n"
        "1 15.999\n"
        "2 1.008\n\n"
        "Atoms # full\n\n"
        "1 1 1 0.0 10.00 10.00 10.00\n"
        "2 1 2 0.0 10.96 10.00 10.00\n"
        "3 1 2 0.0 9.68 10.90 10.00\n"
        "4 1 1 0.0 10.00 10.00 11.52\n"
        "5 1 2 0.0 10.85 10.45 12.10\n"
        f"{bond_section}"
    )


def render_input(
    mode: str,
    dprc_plugin: Path,
    model: Path,
    data_file: Path,
    result: Path,
    type_names: str = "O H",
) -> str:
    """Render one of the three special_bonds invariance calculations."""
    dprc = require_lammps_token(dprc_plugin)
    model_path = require_lammps_token(model)
    data_path = require_lammps_token(data_file)
    result_path = require_lammps_token(result)

    compact = (
        f"dprc/deepmd/batch {model_path} partition_batch yes "
        "center_group qm environment_cutoff 3.0 "
        "include_molecule no"
    )
    commands: list[str] = [
        f"plugin load {dprc}",
        "units real",
        "atom_style full",
        "atom_modify map array",
        "newton on",
        "boundary p p p",
    ]
    if mode == "unbonded":
        commands.extend(
            [
                "bond_style none",
                f"read_data {data_path}",
                "group qm id 1 2 3",
                f"pair_style {compact}",
                f"pair_coeff * * {type_names}",
                "special_bonds lj/coul 1.0 1.0 1.0",
            ]
        )
    elif mode == "bonded_no_kspace":
        commands.extend(
            [
                "bond_style zero",
                f"read_data {data_path}",
                "bond_coeff 1 1.0",
                "group qm id 1 2 3",
                f"pair_style {compact}",
                f"pair_coeff * * {type_names}",
                "special_bonds amber",
            ]
        )
    elif mode == "bonded_kspace_overlay":
        commands.extend(
            [
                "bond_style zero",
                f"read_data {data_path}",
                "bond_coeff 1 1.0",
                "group qm id 1 2 3",
                f"pair_style hybrid/overlay coul/long 8.0 {compact}",
                "pair_coeff * * coul/long",
                f"pair_coeff * * dprc/deepmd/batch {type_names}",
                "special_bonds amber",
                "kspace_style pppm 1.0e-5",
                "kspace_modify gewald 0.3",
            ]
        )
    else:
        raise ValueError(f"unknown calculation mode: {mode}")

    commands.extend(
        [
            "neighbor 2.0 bin",
            "neigh_modify every 1 delay 0 check yes",
        ]
    )

    force_variables: list[str] = []
    force_fields: list[str] = []
    for atom_id in range(1, ATOM_COUNT + 1):
        for dimension in "xyz":
            name = f"f{dimension}{atom_id}"
            force_variables.append(f"variable {name} equal f{dimension}[{atom_id}]")
            force_fields.append(f"{name}=$(v_{name}:%.16e)")
    commands.extend(force_variables)
    commands.extend(
        [
            "thermo 1",
            "thermo_style custom step pe",
            "run 0",
            f'print "energy=$(pe:%.16e) {" ".join(force_fields)}" '
            f"file {result_path} screen no",
        ]
    )
    return "\n".join(commands) + "\n"


def parse_result(path: Path) -> dict[str, float]:
    """Parse the key=value energy and force record emitted by LAMMPS."""
    values: dict[str, float] = {}
    for token in path.read_text(encoding="utf-8").split():
        key, separator, raw_value = token.partition("=")
        if not separator:
            raise ValueError(f"invalid result token {token!r}")
        value = float(raw_value)
        if not math.isfinite(value):
            raise ValueError(f"non-finite result {key}={value}")
        values[key] = value
    expected = {"energy"}
    expected.update(
        f"f{dimension}{atom_id}"
        for atom_id in range(1, ATOM_COUNT + 1)
        for dimension in "xyz"
    )
    if values.keys() != expected:
        raise ValueError(f"unexpected result fields {sorted(values)}")
    return values


def run_mode(
    executable: Path,
    mode: str,
    dprc_plugin: Path,
    model: Path,
    directory: Path,
    type_names: str,
) -> tuple[dict[str, float], str]:
    """Run one calculation mode and return parsed energy/forces and stdout."""
    data_file = directory / f"{mode}.data"
    data_file.write_text(
        render_data(with_bonds=(mode != "unbonded")),
        encoding="utf-8",
    )
    input_file = directory / f"in.{mode}"
    result_file = directory / f"{mode}.txt"
    input_file.write_text(
        render_input(mode, dprc_plugin, model, data_file, result_file, type_names),
        encoding="utf-8",
    )
    process = subprocess.run(
        [
            str(executable),
            "-log",
            "none",
            "-in",
            str(input_file),
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if process.returncode != 0:
        raise RuntimeError(
            f"LAMMPS {mode} calculation failed with exit {process.returncode}:\n"
            f"{process.stdout}"
        )
    return parse_result(result_file), process.stdout


def compare_against_reference(
    reference: dict[str, float],
    candidate: dict[str, float],
) -> tuple[float, float]:
    """Return absolute energy delta and max absolute force component delta."""
    energy_delta = abs(candidate["energy"] - reference["energy"])
    max_force_delta = 0.0
    for atom_id in range(1, ATOM_COUNT + 1):
        for dimension in "xyz":
            key = f"f{dimension}{atom_id}"
            max_force_delta = max(
                max_force_delta, abs(candidate[key] - reference[key])
            )
    return energy_delta, max_force_delta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lammps", type=Path, required=True)
    parser.add_argument("--dprc-plugin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--type-names", type=str, default="O H")
    parser.add_argument("--deepmd-revision", type=str, default="")
    parser.add_argument("--evidence", type=Path, default=None)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="dprc-special-bonds-") as tmp:
        directory = Path(tmp)
        ref, _ = run_mode(
            args.lammps,
            "unbonded",
            args.dprc_plugin,
            args.model,
            directory,
            args.type_names,
        )
        no_kspace, _ = run_mode(
            args.lammps,
            "bonded_no_kspace",
            args.dprc_plugin,
            args.model,
            directory,
            args.type_names,
        )
        kspace_overlay, _ = run_mode(
            args.lammps,
            "bonded_kspace_overlay",
            args.dprc_plugin,
            args.model,
            directory,
            args.type_names,
        )

    d_e_no_ks, d_f_no_ks = compare_against_reference(ref, no_kspace)
    d_e_ks, d_f_ks = compare_against_reference(ref, kspace_overlay)

    summary = {
        "lammps_sha256": sha256(args.lammps),
        "dprc_plugin_sha256": sha256(args.dprc_plugin),
        "model_sha256": sha256(args.model),
        "deepmd_revision": args.deepmd_revision,
        "unbonded_energy_kcal_mol": ref["energy"],
        "bonded_no_kspace": {
            "energy_kcal_mol": no_kspace["energy"],
            "abs_energy_delta_kcal_mol": d_e_no_ks,
            "max_abs_force_delta_kcal_mol_A": d_f_no_ks,
        },
        "bonded_kspace_overlay": {
            "energy_kcal_mol": kspace_overlay["energy"],
            "abs_energy_delta_kcal_mol": d_e_ks,
            "max_abs_force_delta_kcal_mol_A": d_f_ks,
        },
        "energy_tolerance_kcal_mol": ENERGY_TOLERANCE,
        "force_tolerance_kcal_mol_A": FORCE_TOLERANCE,
    }
    if args.evidence is not None:
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))

    if d_e_no_ks > ENERGY_TOLERANCE or d_f_no_ks > FORCE_TOLERANCE:
        print(
            f"FAIL: bonded_no_kspace diverged from unbonded reference "
            f"(dE={d_e_no_ks:.6e}, dF={d_f_no_ks:.6e})",
            file=sys.stderr,
        )
        return 1
    if d_e_ks > ENERGY_TOLERANCE or d_f_ks > FORCE_TOLERANCE:
        print(
            f"FAIL: bonded_kspace_overlay diverged from unbonded reference "
            f"(dE={d_e_ks:.6e}, dF={d_f_ks:.6e})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
