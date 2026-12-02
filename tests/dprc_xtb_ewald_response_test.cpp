#include "math_const.h"
#include "qmmm_xtb_ewald.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

using LAMMPS_NS::DPRCXtbEwald;
using namespace LAMMPS_NS::MathConst;

struct ReferenceKTerm {
  double k[3];
  double coefficient;
};

std::vector<ReferenceKTerm>
build_reference_kterms(const DPRCXtbEwald::CellMatrix &cell, double alpha,
                       const std::array<int, 3> &kmax, int ksqmax,
                       double &volume) {
  const double determinant = cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) -
                             cell[1] * (cell[3] * cell[8] - cell[5] * cell[6]) +
                             cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]);
  volume = determinant;

  const double inverse[9] = {
      (cell[4] * cell[8] - cell[5] * cell[7]) / determinant,
      (cell[2] * cell[7] - cell[1] * cell[8]) / determinant,
      (cell[1] * cell[5] - cell[2] * cell[4]) / determinant,
      (cell[5] * cell[6] - cell[3] * cell[8]) / determinant,
      (cell[0] * cell[8] - cell[2] * cell[6]) / determinant,
      (cell[2] * cell[3] - cell[0] * cell[5]) / determinant,
      (cell[3] * cell[7] - cell[4] * cell[6]) / determinant,
      (cell[1] * cell[6] - cell[0] * cell[7]) / determinant,
      (cell[0] * cell[4] - cell[1] * cell[3]) / determinant};

  std::vector<ReferenceKTerm> terms;
  for (int ix = 0; ix <= kmax[0]; ++ix) {
    const int iylo = (ix == 0) ? 0 : -kmax[1];
    for (int iy = iylo; iy <= kmax[1]; ++iy) {
      const int izlo = (ix == 0 && iy == 0) ? 1 : -kmax[2];
      for (int iz = izlo; iz <= kmax[2]; ++iz) {
        const int isq = ix * ix + iy * iy + iz * iz;
        if (isq == 0 || isq > ksqmax)
          continue;
        ReferenceKTerm term{};
        const double integer_k[3] = {static_cast<double>(ix),
                                     static_cast<double>(iy),
                                     static_cast<double>(iz)};
        for (int dim = 0; dim < 3; ++dim) {
          term.k[dim] = MY_2PI * (inverse[dim] * integer_k[0] +
                                  inverse[3 + dim] * integer_k[1] +
                                  inverse[6 + dim] * integer_k[2]);
        }
        const double ksq = term.k[0] * term.k[0] + term.k[1] * term.k[1] +
                           term.k[2] * term.k[2];
        term.coefficient =
            4.0 * MY_PI / volume * std::exp(-ksq / (4.0 * alpha * alpha)) / ksq;
        terms.push_back(term);
      }
    }
  }
  return terms;
}

std::vector<double> reference_response(const DPRCXtbEwald::CellMatrix &cell,
                                       double alpha,
                                       const std::array<int, 3> &kmax,
                                       int ksqmax,
                                       const std::vector<double> &x) {
  double volume = 0.0;
  const auto kterms = build_reference_kterms(cell, alpha, kmax, ksqmax, volume);
  const int n = static_cast<int>(x.size() / 3);
  std::vector<double> matrix(static_cast<std::size_t>(n) * n,
                             -MY_PI / (alpha * alpha * volume));
  for (const auto &term : kterms) {
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        const double phase = term.k[0] * (x[3 * i] - x[3 * j]) +
                             term.k[1] * (x[3 * i + 1] - x[3 * j + 1]) +
                             term.k[2] * (x[3 * i + 2] - x[3 * j + 2]);
        matrix[static_cast<std::size_t>(i) * n + j] +=
            2.0 * term.coefficient * std::cos(phase);
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    matrix[static_cast<std::size_t>(i) * n + i] -= 2.0 * alpha / MY_PIS;
    for (int j = 0; j < i; ++j) {
      const double dx = x[3 * i] - x[3 * j];
      const double dy = x[3 * i + 1] - x[3 * j + 1];
      const double dz = x[3 * i + 2] - x[3 * j + 2];
      const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
      const double correction = std::erf(alpha * r) / r;
      matrix[static_cast<std::size_t>(i) * n + j] -= correction;
      matrix[static_cast<std::size_t>(j) * n + i] -= correction;
    }
  }
  return matrix;
}

int verify_case(const char *label, const DPRCXtbEwald::CellMatrix &cell,
                double alpha, const std::array<int, 3> &kmax, int ksqmax,
                const std::vector<double> &x, const std::vector<double> &q) {
  DPRCXtbEwald ewald;
  ewald.setup(cell, alpha, kmax, ksqmax);
  std::vector<double> actual;
  ewald.response(x, actual);
  const std::vector<double> expected =
      reference_response(cell, alpha, kmax, ksqmax, x);
  const int n = static_cast<int>(x.size() / 3);
  if (actual.size() != expected.size()) {
    std::fprintf(stderr, "%s: size mismatch %zu vs %zu\n", label, actual.size(),
                 expected.size());
    return 1;
  }

  double max_abs_diff = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const std::size_t ij = static_cast<std::size_t>(i) * n + j;
      const std::size_t ji = static_cast<std::size_t>(j) * n + i;
      if (actual[ij] != actual[ji]) {
        std::fprintf(stderr,
                     "%s: symmetry mismatch at (%d,%d): %.17g vs %.17g\n",
                     label, i, j, actual[ij], actual[ji]);
        return 2;
      }
      max_abs_diff =
          std::max(max_abs_diff, std::abs(actual[ij] - expected[ij]));
    }
  }
  if (max_abs_diff > 1.0e-13) {
    std::fprintf(stderr, "%s: max_abs_diff %.3e exceeds 1e-13\n", label,
                 max_abs_diff);
    return 3;
  }

  const double actual_energy = ewald.energy(x, q);
  double expected_energy = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      expected_energy +=
          0.5 * q[i] * expected[static_cast<std::size_t>(i) * n + j] * q[j];
    }
  }
  if (std::abs(actual_energy - expected_energy) > 1.0e-12) {
    std::fprintf(stderr, "%s: energy mismatch %.17g vs %.17g\n", label,
                 actual_energy, expected_energy);
    return 4;
  }
  return 0;
}

} // namespace

int main() {
  // 1. Orthogonal cell matching CHA QM/MM Ewald parameters (N=87, kmax=8,
  // ksqmax=100).
  {
    const DPRCXtbEwald::CellMatrix cell = {79.5, 0.0, 0.0, 0.0, 79.5,
                                           0.0,  0.0, 0.0, 79.5};
    constexpr int kAtoms = 87;
    std::vector<double> x(3 * kAtoms);
    std::vector<double> q(kAtoms);
    for (int i = 0; i < kAtoms; ++i) {
      const double idx = static_cast<double>(i);
      x[3 * i + 0] = 28.0 + 0.41 * idx + 1.3 * std::sin(0.7 * idx);
      x[3 * i + 1] = 35.0 + 0.29 * idx + 1.1 * std::cos(0.5 * idx);
      x[3 * i + 2] = 40.0 + 0.37 * idx + 0.9 * std::sin(1.1 * idx);
      q[i] = (i % 2 == 0 ? 0.35 : -0.35) + 0.01 * std::cos(idx);
    }
    if (const int status =
            verify_case("orthogonal_cha87", cell, 0.25, {8, 8, 8}, 100, x, q);
        status != 0) {
      return status;
    }
  }

  // 2. General triclinic cell with off-diagonal lattice vectors.
  {
    const DPRCXtbEwald::CellMatrix cell = {24.0, 3.2, -1.7, 0.0, 21.5,
                                           2.4,  0.0, 0.0,  26.0};
    constexpr int kAtoms = 23;
    std::vector<double> x(3 * kAtoms);
    std::vector<double> q(kAtoms);
    for (int i = 0; i < kAtoms; ++i) {
      const double idx = static_cast<double>(i);
      x[3 * i + 0] = -4.5 + 0.85 * idx;
      x[3 * i + 1] = 2.1 + 0.63 * idx + 0.4 * std::sin(idx);
      x[3 * i + 2] = 7.3 - 0.51 * idx + 0.3 * std::cos(1.3 * idx);
      q[i] = 0.25 * std::sin(0.9 * idx);
    }
    if (const int status =
            verify_case("triclinic_23", cell, 0.31, {5, 6, 5}, 45, x, q);
        status != 0) {
      return status;
    }
  }

  // 3. Edge cases: empty, single atom, and coincident atoms.
  {
    const DPRCXtbEwald::CellMatrix cell = {20.0, 0.0, 0.0, 0.0, 20.0,
                                           0.0,  0.0, 0.0, 20.0};
    DPRCXtbEwald ewald;
    ewald.setup(cell, 0.3, {3, 3, 3}, 12);

    std::vector<double> empty_matrix(4, 1.0);
    ewald.response({}, empty_matrix);
    if (!empty_matrix.empty()) {
      std::fprintf(stderr, "empty_case: expected empty response matrix\n");
      return 5;
    }

    if (const int status = verify_case("single_atom", cell, 0.3, {3, 3, 3}, 12,
                                       {1.2, -3.4, 5.6}, {0.75});
        status != 0) {
      return status;
    }

    bool threw = false;
    try {
      std::vector<double> bad;
      ewald.response({1.0, 2.0, 3.0, 1.0, 2.0, 3.0}, bad);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    if (!threw) {
      std::fprintf(stderr, "coincident_case: expected invalid_argument\n");
      return 6;
    }
  }

  return 0;
}
