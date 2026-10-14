#pragma once
// UDI factory for BitLSM-Global. Builds SSTs with GlobalSABIBuilder, reads
// them with the core SABIReader. Name() is "SABIFactory". RocksDB keys the
// index block by factory name, so SSTs written here open under
// bit_lsm::BitLSM.
#include <memory>

#include "bin_policy.h"
#include "sabi.h"

namespace experiment::global_bins {

class GlobalSABIFactory : public rocksdb::UserDefinedIndexFactory {
 public:
  // Aborts if the policy was not built for this schema.
  GlobalSABIFactory(const bit_lsm::BitLSMOptions& options,
                    std::shared_ptr<const BinPolicy> policy);

  const char* Name() const override { return "SABIFactory"; }
  rocksdb::UserDefinedIndexBuilder* NewBuilder() const override;
  std::unique_ptr<rocksdb::UserDefinedIndexReader> NewReader(
      rocksdb::Slice& index_block) const override;
  rocksdb::Status NewReader(
      const rocksdb::UserDefinedIndexOption& option,
      rocksdb::Slice& index_block,
      std::unique_ptr<rocksdb::UserDefinedIndexReader>& reader) const override;

 private:
  bit_lsm::BitLSMOptions options_;
  bit_lsm::SABISchema schema_;
  std::shared_ptr<const BinPolicy> policy_;
  // Readers only. Flush and compaction open input SSTs with the core's reader.
  bit_lsm::SABIFactory reader_factory_;
};

}  // namespace experiment::global_bins
