#ifndef LAMMPS_DPRC_PAIR_DPRC_DEEPMD_BATCH_H
#define LAMMPS_DPRC_PAIR_DPRC_DEEPMD_BATCH_H

#include "deepmd_partition_broker.h"
#include "pair.h"
#include "partition_roots.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace LAMMPS_NS {

// Host-side LAMMPS publication adapter for the broker-owned DeePMD canonical
// batch.  Each partition is deliberately restricted to one MPI rank: compact
// center/environment selection and periodic image enumeration are performed
// directly over local atoms with an internal QM-centered candidate cache so
// LAMMPS does not have to maintain a full system-wide neighbor list, then
// independent partition graphs are evaluated together by one GPU-local C API
// model instance.
class PairDPRCDeepMDBatch final : public Pair {
 public:
  explicit PairDPRCDeepMDBatch(class LAMMPS *);
  ~PairDPRCDeepMDBatch() override;

  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  void *extract(const char *, int &) override;

 private:
  struct BoxGeometry {
    int triclinic = 0;
    int periodic[3] = {0, 0, 0};
    std::array<double, 6> h{};  // LAMMPS Voigt: xx, yy, zz, yz, xz, xy
    // Upper-triangular inverse of H (maps Cartesian displacement -> fractional)
    double inv00 = 0.0;
    double inv11 = 0.0;
    double inv22 = 0.0;
    double inv01 = 0.0;
    double inv12 = 0.0;
    double inv02 = 0.0;
    // Perpendicular cell thicknesses along the three lattice axes.
    double width[3] = {0.0, 0.0, 0.0};

    bool same_box(const BoxGeometry &other) const noexcept;
  };

  void allocate();
  BoxGeometry current_box_geometry() const;
  void invalidate_candidate_cache() const noexcept;
  void refresh_candidate_cache(const BoxGeometry &box) const;
  void build_compact_graph(DPRC::DeepmdCanonicalGraph &,
                           std::vector<int> &node_to_atom) const;
  std::vector<unsigned char> select_model_atoms(const BoxGeometry &box) const;
  void check_collective_build_status(bool failed,
                                     std::string diagnostic) const;
  std::vector<std::string> model_type_names() const;

  std::string model_path_;
  std::string center_group_id_;
  int center_group_bit_ = 0;
  double environment_cutoff_ = 0.0;
  double model_cutoff_ = 0.0;
  double distance_unit_factor_ = 1.0;
  double energy_unit_factor_ = 1.0;
  double force_unit_factor_ = 1.0;
  bool include_molecule_ = true;
  int gpu_rank_ = 0;

  std::vector<int> type_index_map_;
  double **scale_ = nullptr;
  std::unique_ptr<DPRC::PartitionRoots> roots_;
  std::unique_ptr<DPRC::DeepmdPartitionBroker> broker_;

  // Internal QM-centered candidate cache replacing LAMMPS's full neighbor list.
  // Invalidated automatically when any atom moves beyond half the cache skin,
  // local atom indices/tags reorder, atom count changes, or the box changes.
  mutable bool cache_valid_ = false;
  mutable int cache_nlocal_ = 0;
  mutable double cache_skin_ = 0.0;
  mutable BoxGeometry cache_box_{};
  mutable std::vector<tagint> cache_ref_tags_;
  mutable std::vector<double> cache_ref_x_;
  mutable std::vector<int> cache_centers_;
  mutable std::vector<int> cache_candidates_;
  mutable std::vector<int> cache_mol_candidates_;
};

}  // namespace LAMMPS_NS

#endif
