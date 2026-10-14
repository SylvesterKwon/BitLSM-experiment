// Merging iterator for the SAI baseline, same shape as the embedded baseline's
// EmbeddedMergingIterator.

#include "sai_iterator.h"

#include <bit_lsm_query.h>

#include <cassert>
#include <iostream>

#include "db/column_family.h"
#include "db/memtable.h"
#include "db/version_set.h"
#include "rocksdb/options.h"
#include "table/block_based/block_based_table_reader.h"
#include "table/format.h"

namespace experiment::sai {

using namespace rocksdb;

SAIMergingIterator::SAIMergingIterator(SuperVersion* sv,
                                       bit_lsm::BitLSMOptions options,
                                       bit_lsm::BitLSMQuery query, SAIPlan plan,
                                       bool track_source_versions)
    : sv_(sv),
      cfd_(sv_->cfd),
      options_(options),
      query_(std::move(query)),
      plan_(std::move(plan)),
      v_(sv_->current),
      tc_(cfd_->table_cache()),
      storage_info_(v_->storage_info()),
      icmp_(storage_info_->InternalComparator()),
      cf_opts_(sv->mutable_cf_options),
      heap_(SAIIteratorComparator(icmp_)) {
  // Active memtable.
  rocksdb::ReadOnlyMemTable* active_mem = sv_->mem;
  if (active_mem != nullptr) {
    rocksdb::MemTable* mem = static_cast<rocksdb::MemTable*>(active_mem);
    ch_iters_.push_back(new SAIMemTableIterator(mem, options_, query_));
  }
  // Immutable memtables.
  MemTableListVersion* memtable_list_version_ = sv_->imm;
  if (memtable_list_version_ != nullptr) {
    for (ReadOnlyMemTable* imm_mem : memtable_list_version_->GetMemTables()) {
      rocksdb::MemTable* mem = static_cast<rocksdb::MemTable*>(imm_mem);
      ch_iters_.push_back(new SAIMemTableIterator(mem, options_, query_));
    }
  }

  // One SAITableIterator per L0 SST.
  TableCache::CacheInterface cache_interface = tc_->get_cache();
  const std::vector<FileMetaData*>& l0_files = storage_info_->LevelFiles(0);
  for (FileMetaData* meta : l0_files) {
    TableCache::TypedHandle* table_handle = nullptr;
    ReadOptions ro;
    Status s = tc_->FindTable(ro, *cfd_->soptions(), *icmp_, *meta,
                              &table_handle, cf_opts_);
    if (!s.ok()) {
      // Record the failure. SeekToFirst() then refuses to scan.
      std::cerr << "[SAIMergingIterator]: Failed to load L0 file "
                << meta->fd.GetNumber() << ": " << s.ToString() << "\n";
      if (status_.ok()) status_ = s;
      continue;
    }
    TableReader* table = cache_interface.Value(table_handle);
    BlockBasedTable* bbt = static_cast<BlockBasedTable*>(table);

    ch_iters_.push_back(new SAITableIterator(
        bbt, options_, query_, plan_, track_source_versions,
        /*source_level=*/0, meta->fd.GetNumber(),
        meta->num_range_deletions > 0));
    l0_handles_.push_back(table_handle);
  }

  // L1+ level iterators.
  for (uint32_t level = 1; level < storage_info_->num_non_empty_levels();
       ++level) {
    if (storage_info_->NumLevelFiles(level) > 0) {
      ch_iters_.push_back(new SAILevelIterator(sv, level, options_, query_,
                                               plan_, track_source_versions));
    }
  }
}

SAIMergingIterator::~SAIMergingIterator() {
  for (auto* ch : ch_iters_) delete ch;
  ch_iters_.clear();

  for (auto* handle : l0_handles_) tc_->get_cache().Release(handle);
  l0_handles_.clear();
}

void SAIMergingIterator::SeekToFirst() {
  while (!heap_.empty()) heap_.pop();
  valid_ = false;

  // A child failed to open. No partial merge.
  if (!status_.ok()) return;

  // Seek every child and push the valid ones.
  for (auto* child : ch_iters_) {
    child->SeekToFirst();
    if (child->Valid()) {
      heap_.push(child);
      continue;
    }
    // Invalid with OK status is end-of-data. The first non-OK status ends the
    // merge.
    if (!child->status().ok()) {
      status_ = child->status();
      while (!heap_.empty()) heap_.pop();
      return;
    }
  }

  if (!heap_.empty()) {
    valid_ = true;
  }
}

void SAIMergingIterator::Next() {
  assert(Valid());

  SAIInternalIterator* top_iter = heap_.top();
  heap_.pop();
  top_iter->Next();
  if (top_iter->Valid()) {
    heap_.push(top_iter);
  } else if (!top_iter->status().ok()) {
    // Child error: stop.
    status_ = top_iter->status();
    while (!heap_.empty()) heap_.pop();
    valid_ = false;
    return;
  }

  valid_ = !heap_.empty();
}

Slice SAIMergingIterator::key() const {
  assert(Valid());
  return heap_.top()->key();
}

Slice SAIMergingIterator::value() const {
  assert(Valid());
  return heap_.top()->value();
}

}  // namespace experiment::sai
