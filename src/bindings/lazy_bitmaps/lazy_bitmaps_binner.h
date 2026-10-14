#pragma once
// Bin assignment for the Lazy Bitmaps baseline, BitLSM's binning rule with
// global (oracle) boundaries. kRange boundaries are 8-byte big-endian okeys,
// bin = (boundaries <= value) - 1. kEquality is one bitmap per distinct value.
// A policy that groups values is refused. The policy is a global_bin_policy
// file or equal-width bins over the schema's [min, max]. The one in force is
// saved beside the DB as kSidecar. A reopen needs no flag.
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bit_lsm_option.h"
#include "global_bins/bin_policy.h"

namespace experiment::lazy_bitmaps {

inline constexpr const char* kSidecar = "lazy_bitmaps.policy";

class Binner {
 public:
  // Refuses a policy built for another rho or schema, or one that groups
  // categorical values.
  static std::unique_ptr<Binner> FromPolicy(
      std::shared_ptr<const global_bins::BinPolicy> policy,
      const bit_lsm::BitLSMOptions& opts, std::string* error);

  // Synthetic policy. round(1/rho) equal-width bins per kRange attribute over
  // [range_min, range_max]. kEquality bitmap_nums = cardinality. Fails on a
  // cardinality above 1/rho.
  static bool UniformPolicy(const bit_lsm::BitLSMOptions& opts,
                            const std::vector<double>& range_min,
                            const std::vector<double>& range_max,
                            const std::vector<int>& cardinalities,
                            global_bins::BinPolicy* out, std::string* error);

  uint32_t Bins(uint32_t attr) const { return policy_->bitmap_nums[attr]; }
  // Bin of v, kRange only. A value outside the boundaries goes to the edge bin
  // and is counted in clamped().
  uint32_t Bin(uint32_t attr, double v) const;
  uint64_t clamped() const { return clamped_.load(std::memory_order_relaxed); }
  const global_bins::BinPolicy& policy() const { return *policy_; }

 private:
  explicit Binner(std::shared_ptr<const global_bins::BinPolicy> p)
      : policy_(std::move(p)) {}

  std::shared_ptr<const global_bins::BinPolicy> policy_;
  mutable std::atomic<uint64_t> clamped_{0};
};

}  // namespace experiment::lazy_bitmaps
