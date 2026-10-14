#pragma once
// SAI baseline DB wrapper, same shape as the embedded baseline's EmbeddedDB.
// Installs SAIIndexFactory and carries the intersection_limit knob.
#include <rocksdb/db.h>
#include <rocksdb/options.h>
#include <rocksdb/table.h>
#include <memory>
#include <string>
#include <variant>
#include <vector>
#include "bit_lsm_option.h"
#include "bit_lsm_utils.h"
#include "bit_lsm_query.h"

using Attr =
    std::variant<std::monostate, int64_t, uint64_t, double, std::string>;

namespace experiment::sai {

// Defined in sai_iterator.h. sai_db.cpp includes it where the unique_ptr
// destructor is instantiated.
class SAIIterator;

class SAIDB {
 private:
  rocksdb::DB* db_;
  std::string db_path_;
  std::vector<rocksdb::ColumnFamilyHandle*> cf_handles_;
  rocksdb::Options rocksdb_options_;
  bit_lsm::BitLSMOptions bit_lsm_options_;
  bit_lsm::ValueLayout layout_{bit_lsm_options_};  // built once, see SAICodec
  int intersection_limit_;

 public:
  SAIDB(const std::string& db_path, const bit_lsm::BitLSMOptions& bit_lsm_options,
        const rocksdb::Options& rocksdb_options,
        const rocksdb::BlockBasedTableOptions& table_options,
        int intersection_limit);
  ~SAIDB();
  rocksdb::Status Put(const std::string& pk, const std::vector<Attr>& attrs,
                      const std::string& payload);
  std::unique_ptr<SAIIterator> NewIterator(bit_lsm::BitLSMQuery& query);
  rocksdb::DB* GetInternalDB() { return db_; }
};

}  // namespace experiment::sai
