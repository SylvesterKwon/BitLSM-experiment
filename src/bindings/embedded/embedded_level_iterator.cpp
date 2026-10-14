// Corresponds to BitLSM's BitLSMLevelIterator.

#include "embedded_iterator.h"

#include <bit_lsm_query.h>

#include <cassert>
#include <cstdint>
#include <iostream>

#include "db/column_family.h"
#include "db/version_set.h"
#include "rocksdb/options.h"
#include "table/block_based/block_based_table_reader.h"
#include "table/format.h"

namespace experiment::embedded {

using namespace rocksdb;

EmbeddedLevelIterator::EmbeddedLevelIterator(SuperVersion* sv, uint32_t level,
                                             bit_lsm::BitLSMOptions options,
                                             bit_lsm::BitLSMQuery query,
                                             bool track_source_versions)
    : sv_(sv),
      cfd_(sv->cfd),
      level_(level),
      options_(options),
      query_(std::move(query)),
      v_(sv->current),
      tc_(cfd_->table_cache()),
      storage_info_(v_->storage_info()),
      icmp_(storage_info_->InternalComparator()),
      cf_opts_(sv_->mutable_cf_options),
      files_(storage_info_->LevelFiles(level_)),
      cur_file_idx_(0),
      cur_table_handle_(nullptr),
      cur_sti_(nullptr),
      track_source_versions_(track_source_versions) {}

int EmbeddedLevelIterator::SourceLevel() const {
  return cur_sti_ ? cur_sti_->SourceLevel() : kMemtableSourceLevel;
}

uint64_t EmbeddedLevelIterator::SourceFileNumber() const {
  return cur_sti_ ? cur_sti_->SourceFileNumber() : 0;
}

bool EmbeddedLevelIterator::SourceHasNewerVersion() const {
  return cur_sti_ ? cur_sti_->SourceHasNewerVersion() : false;
}

EmbeddedLevelIterator::~EmbeddedLevelIterator() {
  if (cur_sti_) delete cur_sti_;
  if (cur_table_handle_) tc_->get_cache().Release(cur_table_handle_);
}

void EmbeddedLevelIterator::LoadFile(size_t idx) {
  valid_ = false;
  TableCache::CacheInterface cache_interface = tc_->get_cache();
  if (cur_sti_ != nullptr) {
    // Save the readahead ramp. The next file resumes it.
    cur_sti_->GetReadaheadState(&readahead_file_info_);
    delete cur_sti_;
    cur_sti_ = nullptr;
  }
  if (cur_table_handle_ != nullptr) {
    cache_interface.Release(cur_table_handle_);
    cur_table_handle_ = nullptr;
  }

  if (idx >= files_.size()) {
    return;
  }

  const ReadOptions& read_options = ReadOptions();
  const FileOptions& file_options = *cfd_->soptions();
  TableCache::TypedHandle* new_table_handle = nullptr;
  const FileMetaData* file_meta = files_[idx];
  const bool no_io = false;

  Status s = tc_->FindTable(read_options, file_options, *icmp_, *file_meta,
                            &new_table_handle, cf_opts_, no_io);
  if (!s.ok()) {
    // Record the failure. Callers stop on status_.
    std::cerr << "Failed to load SST: " << s.ToString() << "\n";
    status_ = s;
    return;
  }
  TableReader* table = cache_interface.Value(new_table_handle);
  BlockBasedTable* bbt = static_cast<BlockBasedTable*>(table);

  cur_table_handle_ = new_table_handle;
  cur_sti_ = new EmbeddedTableIterator(
      bbt, options_, query_, track_source_versions_, static_cast<int>(level_),
      file_meta->fd.GetNumber(), file_meta->num_range_deletions > 0);
  cur_sti_->SetReadaheadState(&readahead_file_info_);
}

void EmbeddedLevelIterator::SeekToFirst() {
  // Sticky failure. A scan that already lost a file stays failed.
  if (!status_.ok()) {
    valid_ = false;
    return;
  }

  cur_file_idx_ = 0;

  while (cur_file_idx_ < files_.size()) {
    LoadFile(cur_file_idx_);
    if (!status_.ok()) return;  // LoadFile failed, valid_ is already false

    if (cur_sti_ != nullptr) {
      cur_sti_->SeekToFirst();
      if (cur_sti_->Valid()) {
        valid_ = true;
        return;
      }
      // !Valid() with a non-OK status is an error. Stop here.
      if (!cur_sti_->status().ok()) {
        status_ = cur_sti_->status();
        return;
      }
    }
    cur_file_idx_++;
  }
}

void EmbeddedLevelIterator::Next() {
  assert(Valid());

  cur_sti_->Next();

  if (!cur_sti_->Valid()) {
    valid_ = false;
    // Read the status before LoadFile() destroys cur_sti_. A mid-file failure
    // ends the scan here.
    if (!cur_sti_->status().ok()) {
      status_ = cur_sti_->status();
      return;
    }
    while (true) {
      cur_file_idx_++;
      if (cur_file_idx_ >= files_.size()) {
        return;
      }
      LoadFile(cur_file_idx_);
      if (!status_.ok()) return;
      if (cur_sti_ != nullptr) {
        cur_sti_->SeekToFirst();
        if (cur_sti_->Valid()) {
          valid_ = true;
          return;
        }
        if (!cur_sti_->status().ok()) {
          status_ = cur_sti_->status();
          return;
        }
      }
    }
  }
}

Slice EmbeddedLevelIterator::key() const {
  assert(Valid());
  return cur_sti_->key();
}

Slice EmbeddedLevelIterator::value() const {
  assert(Valid());
  return cur_sti_->value();
}

}  // namespace experiment::embedded
