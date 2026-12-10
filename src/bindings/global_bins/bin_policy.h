#pragma once
// Oracle binning policy for BitLSM-Global. One set of equi-depth bin
// boundaries computed over the full dataset and shared by every SST. Bin
// counts come from the SABI builder's rule (1 / rho bitmaps per attribute,
// capped by its distinct count) run over the full dataset.
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <rocksdb/status.h>

#include "bit_lsm_encoding.h"
#include "bytes_list.h"

namespace experiment::global_bins {

struct BinPolicy {
  double rho = 0;
  // Rows the policy covers and the dataset they came from.
  uint64_t rows = 0;
  std::string source;
  uint64_t source_bytes = 0;

  std::vector<bit_lsm::IndexType> index_types;
  std::vector<uint32_t> bitmap_nums;
  // kRange: bin_count + 1 boundaries in SABI's memcmp domain.
  // kEquality: (value, bin) sorted by value.
  std::vector<std::variant<bit_lsm::BytesList,
                           std::vector<std::pair<std::string, uint32_t>>>>
      binning_policy;
};

rocksdb::Status SaveBinPolicy(const BinPolicy& policy, const std::string& path);
rocksdb::Status LoadBinPolicy(const std::string& path, BinPolicy* out);

// Checks rho, attribute count and per-attribute index types against the
// schema.
rocksdb::Status CheckBinPolicy(const BinPolicy& policy,
                               const bit_lsm::SABISchema& schema);

}  // namespace experiment::global_bins
