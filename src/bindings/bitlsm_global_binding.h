#pragma once
// BitLSM-Global, BitLSM with oracle (global) bin boundaries from global_bins/.
// With --bin_policy <file> the DB is built through rocksdb::DB with BitLSM's
// options and a GlobalSABIFactory. Without it, bit_lsm::BitLSM queries the DB.
// A flush or compaction under bit_lsm::BitLSM would rewrite SSTs with local
// bins, so the live SST set is checked at Open and Close.
#include <memory>
#include <string>

#include <rocksdb/db.h>

#include "bitlsm_binding.h"
#include "bit_lsm_utils.h"

namespace experiment {

class BitLSMGlobalBinding : public BitLSMBinding {
  // Build mode only.
  std::unique_ptr<rocksdb::DB> raw_db_;
  rocksdb::ColumnFamilyHandle* raw_cf_ = nullptr;
  rocksdb::Options raw_options_;
  rocksdb::ColumnFamilyOptions raw_cf_options_;
  std::unique_ptr<bit_lsm::ValueLayout> layout_;
  BitLSMOptions build_opts_{};
  std::string serialized_value_;
  std::string db_path_;

  bool BuildMode() const { return raw_db_ != nullptr; }
  void OpenRaw();
  void CloseRaw();

 public:
  void Open(int argc, char* argv[], const std::string& db_path,
            const BitLSMOptions& opts) override;
  void Put(const std::string& pk, const std::vector<Attr>& attrs,
           const std::string& payload) override;
  ScanResult Scan(BitLSMQuery& query) override;
  void Close() override;
  WriteStats GetWriteStats() override { return {}; }
  void WaitForQuiescence() override;
  std::string Name() const override { return "bitlsm-global"; }
};

}  // namespace experiment
