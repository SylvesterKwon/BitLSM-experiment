#pragma once
// Composite Keys baseline. The secondary CF stores (attr, value, PK) composite
// keys with empty values. Lookups are prefix seeks.
#include "binding.h"
#include "si_benchmark_common.h"
#include <memory>
#include <optional>
#include <rocksdb/statistics.h>
#include <string>

namespace experiment {

class SICKBinding : public Binding {
  benchmark::SIDBHandles db_;
  BitLSMOptions options_;
  // Built once in Open(), see no_index_binding.h.
  std::optional<bit_lsm::ValueLayout> layout_;
  benchmark::SIStrategy strategy_ = benchmark::SIStrategy::kIndexMerge;
  rocksdb::WriteOptions wo_;
  std::shared_ptr<rocksdb::Statistics> stats_;
  static constexpr uint32_t idx_no_prefix_size_ = 4;
  static constexpr uint32_t si_prefix_length_ = 16;

 public:
  void Open(int argc, char* argv[], const std::string& db_path,
            const BitLSMOptions& opts) override;
  void Put(const std::string& pk, const std::vector<Attr>& attrs,
           const std::string& payload) override;
  ScanResult Scan(BitLSMQuery& query) override;
  void Close() override;
  WriteStats GetWriteStats() override;
  void WaitForQuiescence() override;
  std::string Name() const override { return "si-ck"; }
  std::string ParamSuffix() const override;
};

}  // namespace experiment
