#include "pair_dprc_deepmd_batch.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "dprc_graph_policy.h"
#include "error.h"
#include "force.h"
#include "group.h"
#include "memory.h"
#include "neighbor.h"
#include "update.h"
#include "universe.h"
#include "utils.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace LAMMPS_NS;

namespace {

bool is_keyword(const char *token) {
  return std::strcmp(token, "center_group") == 0 ||
         std::strcmp(token, "environment_cutoff") == 0 ||
         std::strcmp(token, "include_molecule") == 0 ||
         std::strcmp(token, "partition_batch") == 0 ||
         std::strcmp(token, "device") == 0;
}

std::vector<std::string> split_words(const std::string &input) {
  std::istringstream stream(input);
  std::vector<std::string> words;
  for (std::string word; stream >> word;)
    words.push_back(std::move(word));
  return words;
}

}  // namespace

PairDPRCDeepMDBatch::PairDPRCDeepMDBatch(LAMMPS *lmp) : Pair(lmp) {
  manybody_flag = 1;
  one_coeff = 1;
  single_enable = 0;
  restartinfo = 0;
  respa_enable = 0;
  no_virial_fdotr_compute = 1;
  centroidstressflag = CENTROID_AVAIL;
}

PairDPRCDeepMDBatch::~PairDPRCDeepMDBatch() {
  broker_.reset();
  roots_.reset();
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(scale_);
  }
}

void PairDPRCDeepMDBatch::allocate() {
  allocated = 1;
  const int extent = atom->ntypes + 1;
  memory->create(setflag, extent, extent, "dprc/deepmd:setflag");
  memory->create(cutsq, extent, extent, "dprc/deepmd:cutsq");
  memory->create(scale_, extent, extent, "dprc/deepmd:scale");
  for (int i = 1; i < extent; ++i)
    for (int j = i; j < extent; ++j) {
      setflag[i][j] = 0;
      scale_[i][j] = 1.0;
    }
}

void PairDPRCDeepMDBatch::settings(int narg, char **arg) {
  if (narg < 1 || is_keyword(arg[0]))
    utils::missing_cmd_args(FLERR, "pair_style dprc/deepmd/batch", error);
  if (comm->nprocs != 1)
    error->universe_all(
        FLERR,
        "dprc/deepmd/batch requires exactly one MPI rank per LAMMPS partition");
  if (std::strcmp(update->unit_style, "lj") == 0)
    error->universe_all(FLERR,
                        "dprc/deepmd/batch does not support reduced LJ units");

  model_path_ = arg[0];
  center_group_id_.clear();
  environment_cutoff_ = 0.0;
  include_molecule_ = true;
  gpu_rank_ = 0;
  bool partition_batch = true;
  bool center_group_set = false;
  bool environment_cutoff_set = false;
  int index = 1;
  while (index < narg) {
    const std::string keyword = arg[index];
    if (keyword == "center_group") {
      if (center_group_set || index + 1 >= narg || is_keyword(arg[index + 1]))
        error->universe_all(
            FLERR, "center_group requires exactly one static group ID");
      center_group_id_ = arg[index + 1];
      center_group_set = true;
      index += 2;
    } else if (keyword == "environment_cutoff") {
      if (environment_cutoff_set || index + 1 >= narg)
        error->universe_all(
            FLERR, "environment_cutoff requires exactly one value");
      environment_cutoff_ = utils::numeric(FLERR, arg[index + 1], false, lmp);
      if (!std::isfinite(environment_cutoff_) || environment_cutoff_ <= 0.0)
        error->universe_all(
            FLERR, "environment_cutoff must be finite and greater than zero");
      environment_cutoff_set = true;
      index += 2;
    } else if (keyword == "include_molecule") {
      if (index + 1 >= narg)
        error->universe_all(FLERR,
                            "include_molecule requires an explicit yes/no value");
      include_molecule_ =
          utils::logical(FLERR, arg[index + 1], false, lmp) != 0;
      index += 2;
    } else if (keyword == "partition_batch") {
      if (index + 1 >= narg)
        error->universe_all(FLERR,
                            "partition_batch requires an explicit yes/no value");
      partition_batch =
          utils::logical(FLERR, arg[index + 1], false, lmp) != 0;
      index += 2;
    } else if (keyword == "device") {
      if (index + 1 >= narg)
        error->universe_all(FLERR, "device requires a non-negative GPU rank");
      gpu_rank_ = utils::inumeric(FLERR, arg[index + 1], false, lmp);
      if (gpu_rank_ < 0)
        error->universe_all(FLERR, "device must be non-negative");
      index += 2;
    } else {
      error->universe_all(FLERR,
                          "Unknown dprc/deepmd/batch keyword " + keyword);
    }
  }
  if (!center_group_set || !environment_cutoff_set)
    error->universe_all(
        FLERR,
        "dprc/deepmd/batch requires center_group and environment_cutoff");
  if (!partition_batch)
    error->universe_all(
        FLERR,
        "dprc/deepmd/batch is intrinsically partition-batched; use "
        "partition_batch yes");

  distance_unit_factor_ = force->angstrom;
  energy_unit_factor_ = force->boltz / 8.617343e-5;
  force_unit_factor_ = energy_unit_factor_ / distance_unit_factor_;

  broker_.reset();
  roots_.reset();
  try {
    roots_ = std::make_unique<DPRC::PartitionRoots>(
        universe->uworld, comm->me, universe->iworld, universe->nworlds);
    broker_ = std::make_unique<DPRC::DeepmdPartitionBroker>(
        roots_->communicator(), model_path_, gpu_rank_);
  } catch (const std::exception &exception) {
    error->universe_all(FLERR, exception.what());
  }
  model_cutoff_ = broker_->metadata().cutoff * distance_unit_factor_;
}

std::vector<std::string> PairDPRCDeepMDBatch::model_type_names() const {
  return split_words(broker_->metadata().type_map);
}

void PairDPRCDeepMDBatch::coeff(int narg, char **arg) {
  if (broker_ == nullptr)
    error->all(FLERR,
               "pair_style dprc/deepmd/batch must be set before pair_coeff");
  if (narg < 2)
    utils::missing_cmd_args(FLERR, "pair_coeff dprc/deepmd/batch", error);
  int ilo = 0;
  int ihi = 0;
  int jlo = 0;
  int jhi = 0;
  utils::bounds(FLERR, arg[0], 1, atom->ntypes, ilo, ihi, error);
  utils::bounds(FLERR, arg[1], 1, atom->ntypes, jlo, jhi, error);
  if (ilo != 1 || ihi != atom->ntypes || jlo != 1 || jhi != atom->ntypes)
    error->all(FLERR,
               "dprc/deepmd/batch requires pair_coeff * * for all atom types");
  if (narg != atom->ntypes + 2)
    error->all(FLERR,
               "dprc/deepmd/batch pair_coeff requires one element or NULL "
               "for every LAMMPS atom type");
  if (!allocated)
    allocate();

  const std::vector<std::string> model_types = model_type_names();
  if (static_cast<int>(model_types.size()) != broker_->metadata().type_count)
    error->all(FLERR, "DeePMD type_map metadata is internally inconsistent");
  type_index_map_.assign(atom->ntypes, -1);
  for (int type = 0; type < atom->ntypes; ++type) {
    const std::string requested = arg[type + 2];
    if (requested == "NULL")
      continue;
    const auto found =
        std::find(model_types.begin(), model_types.end(), requested);
    if (found == model_types.end())
      error->all(FLERR, "Element " + requested +
                            " is absent from the DeePMD model type_map");
    type_index_map_[type] =
        static_cast<int>(std::distance(model_types.begin(), found));
  }
  for (int i = 1; i <= atom->ntypes; ++i)
    for (int j = i; j <= atom->ntypes; ++j) {
      setflag[i][j] = 1;
      scale_[i][j] = 1.0;
    }
  invalidate_candidate_cache();
}

void PairDPRCDeepMDBatch::init_style() {
  if (type_index_map_.size() != static_cast<std::size_t>(atom->ntypes))
    error->all(FLERR,
               "dprc/deepmd/batch requires a complete pair_coeff type map");
  if (neighbor->nex_type || neighbor->nex_group || neighbor->nex_mol)
    error->all(FLERR,
               "dprc/deepmd/batch does not support neigh_modify exclude");
  if (!atom->tag_enable || atom->map_style == Atom::MAP_NONE)
    error->all(FLERR,
               "dprc/deepmd/batch requires atom IDs and an atom map; add "
               "'atom_modify map yes'");
  const int group_index = group->find(center_group_id_.c_str());
  if (group_index < 0)
    error->all(FLERR, "center_group " + center_group_id_ + " does not exist");
  if (group->dynamic[group_index])
    error->all(FLERR,
               "dprc/deepmd/batch currently requires a static center_group");
  center_group_bit_ = group->bitmask[group_index];
  if (include_molecule_ && !atom->molecule_flag)
    error->all(FLERR,
               "include_molecule yes requires an atom style with molecule IDs");
  if (update->whichflag == 1 &&
      utils::strmatch(update->integrate_style, "^respa"))
    error->all(FLERR, "dprc/deepmd/batch does not support r-RESPA");
  // Do not request a full system-wide LAMMPS CPU neighbor list: every partition
  // owns all local atoms (comm->nprocs == 1), and DPRc only needs atoms near
  // center_group.  Avoiding REQ_FULL prevents ~O(N_total) CPU neighbor rebuilds
  // that otherwise desynchronize batched multi-partition ranks.
  invalidate_candidate_cache();
}

double PairDPRCDeepMDBatch::init_one(int i, int j) {
  scale_[j][i] = scale_[i][j];
  return std::max(model_cutoff_, environment_cutoff_);
}

bool PairDPRCDeepMDBatch::BoxGeometry::same_box(
    const BoxGeometry &other) const noexcept {
  return triclinic == other.triclinic && periodic[0] == other.periodic[0] &&
         periodic[1] == other.periodic[1] && periodic[2] == other.periodic[2] &&
         h == other.h;
}

PairDPRCDeepMDBatch::BoxGeometry
PairDPRCDeepMDBatch::current_box_geometry() const {
  BoxGeometry box;
  box.triclinic = domain->triclinic;
  box.periodic[0] = domain->xperiodic;
  box.periodic[1] = domain->yperiodic;
  box.periodic[2] = domain->zperiodic;
  // LAMMPS stores the upper-triangular restricted-triclinic cell in Voigt
  // order: h = [xx, yy, zz, yz, xz, xy].
  box.h[0] = domain->h[0];
  box.h[1] = domain->h[1];
  box.h[2] = domain->h[2];
  box.h[3] = box.triclinic ? domain->h[3] : 0.0;
  box.h[4] = box.triclinic ? domain->h[4] : 0.0;
  box.h[5] = box.triclinic ? domain->h[5] : 0.0;

  if (box.h[0] <= 0.0 || box.h[1] <= 0.0 || box.h[2] <= 0.0 ||
      !std::isfinite(box.h[0]) || !std::isfinite(box.h[1]) ||
      !std::isfinite(box.h[2]) || !std::isfinite(box.h[3]) ||
      !std::isfinite(box.h[4]) || !std::isfinite(box.h[5]))
    throw std::invalid_argument(
        "canonical DPA4c graph requires a valid positive simulation cell");

  box.inv00 = 1.0 / box.h[0];
  box.inv11 = 1.0 / box.h[1];
  box.inv22 = 1.0 / box.h[2];
  if (box.triclinic) {
    const double yz = box.h[3];
    const double xz = box.h[4];
    const double xy = box.h[5];
    box.inv01 = -xy * box.inv00 * box.inv11;
    box.inv12 = -yz * box.inv11 * box.inv22;
    box.inv02 = (xy * yz - xz * box.h[1]) * box.inv00 * box.inv11 * box.inv22;
    box.width[0] = 1.0 / std::sqrt(box.inv00 * box.inv00 +
                                   box.inv01 * box.inv01 +
                                   box.inv02 * box.inv02);
    box.width[1] = 1.0 / std::sqrt(box.inv11 * box.inv11 +
                                   box.inv12 * box.inv12);
    box.width[2] = box.h[2];
  } else {
    box.width[0] = box.h[0];
    box.width[1] = box.h[1];
    box.width[2] = box.h[2];
  }
  return box;
}

void PairDPRCDeepMDBatch::invalidate_candidate_cache() const noexcept {
  cache_valid_ = false;
  cache_nlocal_ = 0;
  cache_skin_ = 0.0;
  cache_ref_tags_.clear();
  cache_ref_x_.clear();
  cache_centers_.clear();
  cache_candidates_.clear();
  cache_mol_candidates_.clear();
}

namespace {

// Invoke `callback(dx, dy, dz)` for every periodic image of `xj` relative to
// `xi` strictly within `cutoff`.  Handles arbitrary orthogonal, triclinic,
// non-periodic, and small multi-image periodic boxes without relying on LAMMPS
// ghost atoms or pair neighbor lists.
template <class Box, class Callback>
bool visit_periodic_images(const Box &box, const double *xi, const double *xj,
                           bool same_atom, double cutoff, double cutoff_sq,
                           bool throw_on_nonfinite, Callback &&callback) {
  const double dx_raw = xj[0] - xi[0];
  const double dy_raw = xj[1] - xi[1];
  const double dz_raw = xj[2] - xi[2];
  if (!std::isfinite(dx_raw) || !std::isfinite(dy_raw) ||
      !std::isfinite(dz_raw)) {
    if (throw_on_nonfinite)
      throw std::invalid_argument(
          "canonical DPA4c graph contains a non-finite displacement");
    return false;
  }

  // Cauchy-Schwarz bound on integer lattice shifts after wrapping fractional
  // coordinates into [-0.5, 0.5]: |s_k + n_k| < cutoff / width[k] implies
  // |n_k| <= floor(cutoff / width[k] + 0.5).
  const int max_nx =
      box.periodic[0]
          ? static_cast<int>(std::floor(cutoff / box.width[0] + 0.5 + 1.0e-9))
          : 0;
  const int max_ny =
      box.periodic[1]
          ? static_cast<int>(std::floor(cutoff / box.width[1] + 0.5 + 1.0e-9))
          : 0;
  const int max_nz =
      box.periodic[2]
          ? static_cast<int>(std::floor(cutoff / box.width[2] + 0.5 + 1.0e-9))
          : 0;

  // Fast path: large orthogonal box where at most the single minimum-image
  // displacement can lie inside `cutoff`.
  if (!box.triclinic && max_nx == 0 && max_ny == 0 && max_nz == 0) {
    if (same_atom)
      return false;
    const double dx =
        box.periodic[0] ? dx_raw - box.h[0] * std::nearbyint(dx_raw * box.inv00)
                        : dx_raw;
    const double dy =
        box.periodic[1] ? dy_raw - box.h[1] * std::nearbyint(dy_raw * box.inv11)
                        : dy_raw;
    const double dz =
        box.periodic[2] ? dz_raw - box.h[2] * std::nearbyint(dz_raw * box.inv22)
                        : dz_raw;
    if (dx * dx + dy * dy + dz * dz < cutoff_sq) {
      callback(dx, dy, dz);
      return true;
    }
    return false;
  }

  double s0 = box.inv00 * dx_raw + box.inv01 * dy_raw + box.inv02 * dz_raw;
  double s1 = box.inv11 * dy_raw + box.inv12 * dz_raw;
  double s2 = box.inv22 * dz_raw;
  if (box.periodic[0])
    s0 -= std::nearbyint(s0);
  if (box.periodic[1])
    s1 -= std::nearbyint(s1);
  if (box.periodic[2])
    s2 -= std::nearbyint(s2);

  const double h0 = box.h[0];
  const double h1 = box.h[1];
  const double h2 = box.h[2];
  const double yz = box.h[3];
  const double xz = box.h[4];
  const double xy = box.h[5];
  const double d0x = h0 * s0 + xy * s1 + xz * s2;
  const double d0y = h1 * s1 + yz * s2;
  const double d0z = h2 * s2;

  bool found = false;
  for (int nz = -max_nz; nz <= max_nz; ++nz) {
    const double dz = d0z + nz * h2;
    const double base_y = d0y + nz * yz;
    const double base_x = d0x + nz * xz;
    for (int ny = -max_ny; ny <= max_ny; ++ny) {
      const double dy = base_y + ny * h1;
      const double dy2_dz2 = dy * dy + dz * dz;
      if (dy2_dz2 >= cutoff_sq)
        continue;
      const double row_x = base_x + ny * xy;
      for (int nx = -max_nx; nx <= max_nx; ++nx) {
        if (same_atom && nx == 0 && ny == 0 && nz == 0)
          continue;
        const double dx = row_x + nx * h0;
        if (dx * dx + dy2_dz2 < cutoff_sq) {
          if (!callback(dx, dy, dz))
            return true;
          found = true;
        }
      }
    }
  }
  return found;
}

template <class Box>
double orthogonal_min_image_dist_sq(const Box &box, const double *xi,
                                    const double *xj) noexcept {
  double dx = xj[0] - xi[0];
  double dy = xj[1] - xi[1];
  double dz = xj[2] - xi[2];
  if (box.periodic[0])
    dx -= box.h[0] * std::nearbyint(dx * box.inv00);
  if (box.periodic[1])
    dy -= box.h[1] * std::nearbyint(dy * box.inv11);
  if (box.periodic[2])
    dz -= box.h[2] * std::nearbyint(dz * box.inv22);
  return dx * dx + dy * dy + dz * dz;
}

}  // namespace

void PairDPRCDeepMDBatch::refresh_candidate_cache(
    const BoxGeometry &box) const {
  const int nlocal = atom->nlocal;
  const double target_skin = std::max(neighbor->skin, 1.0);
  const double quarter_skin_sq = 0.25 * target_skin * target_skin;
  double **x = atom->x;
  tagint *tag = atom->tag;

  bool need_rebuild = !cache_valid_ || cache_nlocal_ != nlocal ||
                      !cache_box_.same_box(box) || cache_skin_ != target_skin;
  if (!need_rebuild) {
    for (int i = 0; i < nlocal; ++i) {
      if (tag[i] != cache_ref_tags_[static_cast<std::size_t>(i)]) {
        need_rebuild = true;
        break;
      }
      const std::size_t off = 3u * static_cast<std::size_t>(i);
      const double dx = x[i][0] - cache_ref_x_[off + 0];
      const double dy = x[i][1] - cache_ref_x_[off + 1];
      const double dz = x[i][2] - cache_ref_x_[off + 2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      if (!std::isfinite(d2) || d2 > quarter_skin_sq) {
        need_rebuild = true;
        break;
      }
    }
  }
  if (!need_rebuild)
    return;

  cache_valid_ = false;
  cache_nlocal_ = nlocal;
  cache_skin_ = target_skin;
  cache_box_ = box;
  cache_ref_tags_.resize(static_cast<std::size_t>(nlocal));
  cache_ref_x_.resize(3u * static_cast<std::size_t>(nlocal));
  cache_centers_.clear();
  cache_candidates_.clear();
  cache_mol_candidates_.clear();

  for (int i = 0; i < nlocal; ++i) {
    cache_ref_tags_[static_cast<std::size_t>(i)] = tag[i];
    const std::size_t off = 3u * static_cast<std::size_t>(i);
    cache_ref_x_[off + 0] = x[i][0];
    cache_ref_x_[off + 1] = x[i][1];
    cache_ref_x_[off + 2] = x[i][2];
    if ((atom->mask[i] & center_group_bit_) != 0)
      cache_centers_.push_back(i);
  }
  if (cache_centers_.empty())
    throw std::invalid_argument("center_group is empty");

  const double cand_cutoff = environment_cutoff_ + target_skin;
  const double cand_cutoff_sq = cand_cutoff * cand_cutoff;

  // On orthogonal boxes, minimum-image torus distance obeys the triangle
  // inequality unconditionally.  Compute a bounding sphere around center[0] so
  // distant solvent atoms can be rejected in a single O(1) distance check
  // instead of testing every center atom.
  bool use_bounding_sphere = !box.triclinic;
  const double *anchor = x[cache_centers_[0]];
  double sphere_cutoff_sq = 0.0;
  if (use_bounding_sphere) {
    if (!std::isfinite(anchor[0]) || !std::isfinite(anchor[1]) ||
        !std::isfinite(anchor[2])) {
      use_bounding_sphere = false;
    } else {
      double max_center_r2 = 0.0;
      for (const int c : cache_centers_) {
        const double r2 = orthogonal_min_image_dist_sq(box, anchor, x[c]);
        if (!std::isfinite(r2)) {
          use_bounding_sphere = false;
          break;
        }
        if (r2 > max_center_r2)
          max_center_r2 = r2;
      }
      if (use_bounding_sphere) {
        const double sphere_r =
            std::sqrt(max_center_r2) + cand_cutoff + 1.0e-6;
        sphere_cutoff_sq = sphere_r * sphere_r;
      }
    }
  }

  for (int i = 0; i < nlocal; ++i) {
    if ((atom->mask[i] & center_group_bit_) != 0)
      continue;
    if (type_index_map_[atom->type[i] - 1] < 0)
      continue;
    if (use_bounding_sphere) {
      const double r2 = orthogonal_min_image_dist_sq(box, anchor, x[i]);
      if (std::isfinite(r2) && r2 > sphere_cutoff_sq)
        continue;
    }
    bool near_center = false;
    for (const int c : cache_centers_) {
      if (visit_periodic_images(
              box, x[c], x[i], false, cand_cutoff, cand_cutoff_sq, false,
              [](double, double, double) { return false; })) {
        near_center = true;
        break;
      }
    }
    if (near_center)
      cache_candidates_.push_back(i);
  }

  if (include_molecule_) {
    std::vector<tagint> candidate_mols;
    candidate_mols.reserve(cache_candidates_.size());
    for (const int env : cache_candidates_) {
      if (atom->molecule[env] > 0)
        candidate_mols.push_back(atom->molecule[env]);
    }
    std::sort(candidate_mols.begin(), candidate_mols.end());
    candidate_mols.erase(
        std::unique(candidate_mols.begin(), candidate_mols.end()),
        candidate_mols.end());
    for (int i = 0; i < nlocal; ++i) {
      if ((atom->mask[i] & center_group_bit_) != 0)
        continue;
      if (type_index_map_[atom->type[i] - 1] < 0)
        continue;
      if (std::binary_search(candidate_mols.begin(), candidate_mols.end(),
                             atom->molecule[i]))
        cache_mol_candidates_.push_back(i);
    }
  }

  cache_valid_ = true;
}

std::vector<unsigned char>
PairDPRCDeepMDBatch::select_model_atoms(const BoxGeometry &box) const {
  refresh_candidate_cache(box);

  const int nlocal = atom->nlocal;
  std::vector<unsigned char> selected(static_cast<std::size_t>(nlocal), 0);
  int selected_local = 0;
  for (const int c : cache_centers_) {
    if (type_index_map_[atom->type[c] - 1] < 0)
      throw std::invalid_argument(
          "center_group contains an atom mapped to NULL in pair_coeff");
    selected[static_cast<std::size_t>(c)] = 1;
    ++selected_local;
  }

  const double cutoff_sq = environment_cutoff_ * environment_cutoff_;
  double **x = atom->x;
  std::vector<tagint> selection_keys;
  if (include_molecule_)
    selection_keys.reserve(cache_candidates_.size());

  for (const int env : cache_candidates_) {
    if (type_index_map_[atom->type[env] - 1] < 0)
      continue;
    bool in_cutoff = false;
    for (const int c : cache_centers_) {
      if (visit_periodic_images(
              box, x[c], x[env], false, environment_cutoff_, cutoff_sq, false,
              [](double, double, double) { return false; })) {
        in_cutoff = true;
        break;
      }
    }
    if (!in_cutoff)
      continue;
    if (include_molecule_) {
      if (atom->molecule[env] <= 0)
        throw std::invalid_argument(
            "include_molecule yes requires positive molecule IDs for selected "
            "environment atoms");
      selection_keys.push_back(atom->molecule[env]);
    } else if (!selected[static_cast<std::size_t>(env)]) {
      selected[static_cast<std::size_t>(env)] = 1;
      ++selected_local;
    }
  }

  if (include_molecule_ && !selection_keys.empty()) {
    std::sort(selection_keys.begin(), selection_keys.end());
    selection_keys.erase(
        std::unique(selection_keys.begin(), selection_keys.end()),
        selection_keys.end());
    for (const int index : cache_mol_candidates_) {
      if (type_index_map_[atom->type[index] - 1] < 0)
        continue;
      if (std::binary_search(selection_keys.begin(), selection_keys.end(),
                             atom->molecule[index])) {
        if (!selected[static_cast<std::size_t>(index)]) {
          selected[static_cast<std::size_t>(index)] = 1;
          ++selected_local;
        }
      }
    }
  }

  if (selected_local == 0)
    throw std::invalid_argument("compact DeePMD selection contains no atoms");
  return selected;
}

void PairDPRCDeepMDBatch::build_compact_graph(
    DPRC::DeepmdCanonicalGraph &graph,
    std::vector<int> &node_to_atom) const {
  const BoxGeometry box = current_box_geometry();
  const int nlocal = atom->nlocal;
  const std::vector<unsigned char> selected = select_model_atoms(box);
  node_to_atom.clear();
  graph = DPRC::DeepmdCanonicalGraph{};
  graph.timestep = update->ntimestep;
  for (int index = 0; index < nlocal; ++index) {
    if (!selected[static_cast<std::size_t>(index)])
      continue;
    node_to_atom.push_back(index);
  }
  // LAMMPS may reorder local atoms for spatial sorting. Atom IDs are the
  // stable physical identity, so use them for the canonical node axis instead
  // of inheriting an allocator- or timestep-dependent local index order.
  std::sort(node_to_atom.begin(), node_to_atom.end(), [&](int left, int right) {
    return atom->tag[left] < atom->tag[right];
  });

  std::vector<std::size_t> center_nodes;
  center_nodes.reserve(cache_centers_.size());
  double **x = atom->x;
  for (std::size_t node = 0; node < node_to_atom.size(); ++node) {
    const int index = node_to_atom[node];
    if (!std::isfinite(x[index][0]) || !std::isfinite(x[index][1]) ||
        !std::isfinite(x[index][2]))
      throw std::invalid_argument(
          "canonical DPA4c graph contains a non-finite displacement");
    graph.atom_types.push_back(type_index_map_[atom->type[index] - 1]);
    if ((atom->mask[index] & center_group_bit_) != 0)
      center_nodes.push_back(node);
  }

  const double cutoff_sq = model_cutoff_ * model_cutoff_;
  const double inv_distance_unit = 1.0 / distance_unit_factor_;
  std::vector<std::uint32_t> source_counts(node_to_atom.size(), 0);
  graph.destination_row_ptr.reserve(node_to_atom.size() + 1);
  graph.destination_row_ptr.push_back(0);

  struct PendingEdge {
    DPRC::CanonicalEdgeOrderKey key;
  };
  std::vector<PendingEdge> pending;
  for (std::size_t node = 0; node < node_to_atom.size(); ++node) {
    pending.clear();
    const int center = node_to_atom[node];
    const bool destination_is_center =
        (atom->mask[center] & center_group_bit_) != 0;

    auto collect_from = [&](std::size_t source_node) {
      const int owner = node_to_atom[source_node];
      const bool source_is_center =
          (atom->mask[owner] & center_group_bit_) != 0;
      if (!DPRC::keep_dprc_canonical_edge(destination_is_center,
                                          source_is_center))
        return;
      const std::int64_t owner_tag = static_cast<std::int64_t>(atom->tag[owner]);
      const std::uint32_t source_u32 = static_cast<std::uint32_t>(source_node);
      visit_periodic_images(
          box, x[center], x[owner], center == owner, model_cutoff_, cutoff_sq,
          true, [&](double dx, double dy, double dz) {
            pending.push_back(
                {{owner_tag, source_u32,
                  static_cast<float>(dx * inv_distance_unit),
                  static_cast<float>(dy * inv_distance_unit),
                  static_cast<float>(dz * inv_distance_unit)}});
            return true;
          });
    };

    // Because DPRc drops MM--MM edges (keep_dprc_canonical_edge requires at
    // least one center endpoint), environment destinations only need to inspect
    // center sources, while center destinations inspect all selected nodes.
    // Scanning local atoms directly also includes all bonded pairs regardless
    // of special_bonds weights without omitting or duplicating edges.
    if (destination_is_center) {
      for (std::size_t source_node = 0; source_node < node_to_atom.size();
           ++source_node)
        collect_from(source_node);
    } else {
      for (const std::size_t source_node : center_nodes)
        collect_from(source_node);
    }

    std::sort(pending.begin(), pending.end(),
              [](const PendingEdge &left, const PendingEdge &right) {
                return DPRC::canonical_edge_order_less(left.key, right.key);
              });
    for (const PendingEdge &edge : pending) {
      graph.sources.push_back(edge.key.source_node);
      graph.edge_vectors.push_back(edge.key.dx);
      graph.edge_vectors.push_back(edge.key.dy);
      graph.edge_vectors.push_back(edge.key.dz);
      if (source_counts[static_cast<std::size_t>(edge.key.source_node)] ==
          std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error("canonical source degree exceeds uint32");
      ++source_counts[static_cast<std::size_t>(edge.key.source_node)];
    }
    graph.destination_row_ptr.push_back(
        static_cast<std::int64_t>(graph.sources.size()));
  }

  graph.source_row_ptr.resize(node_to_atom.size() + 1, 0);
  for (std::size_t node = 0; node < node_to_atom.size(); ++node)
    graph.source_row_ptr[node + 1] =
        graph.source_row_ptr[node] + source_counts[node];
  std::vector<std::uint32_t> cursor(node_to_atom.size(), 0);
  for (std::size_t node = 0; node < node_to_atom.size(); ++node)
    cursor[node] = static_cast<std::uint32_t>(graph.source_row_ptr[node]);
  graph.source_order.resize(graph.sources.size());
  for (std::size_t edge = 0; edge < graph.sources.size(); ++edge) {
    const std::uint32_t source = graph.sources[edge];
    graph.source_order[cursor[source]++] = static_cast<std::uint32_t>(edge);
  }
}

void PairDPRCDeepMDBatch::check_collective_build_status(
    bool failed, std::string diagnostic) const {
  const MPI_Comm roots = roots_->communicator();
  const int local_failed = failed ? 1 : 0;
  int any_failed = 0;
  if (MPI_Allreduce(&local_failed, &any_failed, 1, MPI_INT, MPI_MAX, roots) !=
      MPI_SUCCESS)
    error->universe_all(FLERR, "DeePMD graph failure reduction failed");
  if (!any_failed)
    return;
  const int candidate = failed ? roots_->rank() : roots_->size();
  int diagnostic_rank = roots_->size();
  if (MPI_Allreduce(&candidate, &diagnostic_rank, 1, MPI_INT, MPI_MIN, roots) !=
      MPI_SUCCESS)
    error->universe_all(FLERR, "DeePMD diagnostic-rank reduction failed");
  int length = roots_->rank() == diagnostic_rank
                   ? static_cast<int>(diagnostic.size())
                   : 0;
  if (MPI_Bcast(&length, 1, MPI_INT, diagnostic_rank, roots) != MPI_SUCCESS)
    error->universe_all(FLERR, "DeePMD diagnostic length broadcast failed");
  if (roots_->rank() != diagnostic_rank)
    diagnostic.resize(static_cast<std::size_t>(length));
  if (MPI_Bcast(diagnostic.empty() ? nullptr : diagnostic.data(), length,
                MPI_CHAR, diagnostic_rank, roots) != MPI_SUCCESS)
    error->universe_all(FLERR, "DeePMD diagnostic broadcast failed");
  error->universe_all(FLERR, diagnostic);
}

void PairDPRCDeepMDBatch::compute(int eflag, int vflag) {
  ev_init(eflag, vflag);
  if (vflag_atom)
    error->universe_all(
        FLERR,
        "dprc/deepmd/batch does not provide the six-component stress/atom; "
        "use compute centroid/stress/atom for the nine-component virial");

  DPRC::DeepmdCanonicalGraph graph;
  std::vector<int> node_to_atom;
  bool build_failed = false;
  std::string build_diagnostic;
  try {
    build_compact_graph(graph, node_to_atom);
  } catch (const std::exception &exception) {
    build_failed = true;
    build_diagnostic = exception.what();
  }
  check_collective_build_status(build_failed, std::move(build_diagnostic));

  try {
    broker_->compute(graph);
  } catch (const std::exception &exception) {
    error->universe_all(FLERR, exception.what());
  }
  const DPRC::DeepmdWindowResultView result =
      broker_->result_for_local_window();
  if (result.node_count != node_to_atom.size())
    error->universe_all(FLERR,
                        "DeePMD broker returned an invalid result extent");

  const double scale = scale_[1][1];
  for (std::size_t node = 0; node < node_to_atom.size(); ++node) {
    const int atom_index = node_to_atom[node];
    atom->f[atom_index][0] +=
        scale * force_unit_factor_ * result.force[3 * node + 0];
    atom->f[atom_index][1] +=
        scale * force_unit_factor_ * result.force[3 * node + 1];
    atom->f[atom_index][2] +=
        scale * force_unit_factor_ * result.force[3 * node + 2];
    if (eflag_atom)
      eatom[atom_index] +=
          scale * energy_unit_factor_ * result.atom_energy[node];
  }

  if (eflag_global) {
    double energy = 0.0;
    for (std::size_t node = 0; node < result.node_count; ++node)
      energy += result.atom_energy[node];
    eng_vdwl += scale * energy_unit_factor_ * energy;
  }
  if (vflag_global) {
    constexpr int component[6] = {0, 4, 8, 3, 6, 7};
    for (int output = 0; output < 6; ++output) {
      double value = 0.0;
      for (std::size_t node = 0; node < result.node_count; ++node)
        value += result.atom_virial[9 * node + component[output]];
      virial[output] += scale * energy_unit_factor_ * value;
    }
  }
  if (cvflag_atom) {
    constexpr int component[9] = {0, 4, 8, 3, 6, 7, 1, 2, 5};
    for (std::size_t node = 0; node < node_to_atom.size(); ++node) {
      const int atom_index = node_to_atom[node];
      for (int output = 0; output < 9; ++output)
        cvatom[atom_index][output] +=
            scale * energy_unit_factor_ *
            result.atom_virial[9 * node + component[output]];
    }
  }
}

void *PairDPRCDeepMDBatch::extract(const char *name, int &dimension) {
  if (std::strcmp(name, "scale") == 0) {
    dimension = 2;
    return scale_;
  }
  return nullptr;
}
