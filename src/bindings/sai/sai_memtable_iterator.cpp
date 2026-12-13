// Memtable iterator for the SAI baseline, same shape as the embedded baseline's
// EmbeddedMemTableIterator.

#include "sai_iterator.h"

#include <bit_lsm_query.h>

#include <cassert>
#include <cstdint>

#include "db/version_set.h"
#include "sai_value_codec.h"
#include "scan_profile.h"
#include "rocksdb/options.h"

using namespace std;
using namespace rocksdb;

namespace experiment::sai {

void SAIMemTableIterator::FindNextValidEntry() {
  valid_ = false;
  Status s;
  uint64_t visited = 0;

  while (iter_->Valid()) {
    ++visited;
    ParsedInternalKey ikey;

    // Skip corrupted key
    s = rocksdb::ParseInternalKey(iter_->key(), &ikey, false);
    if (!s.ok()) {
      iter_->Next();
      continue;
    }

    // MVCC filtering
    if (ikey.sequence > options_.read_seqno) {
      iter_->Next();
      continue;
    }

    // Filter tombstone
    if (ikey.type == rocksdb::kTypeDeletion ||
        ikey.type == rocksdb::kTypeSingleDeletion) {
      iter_->Next();
      continue;
    }

    // Filter by query predicate
    if (SAICodec::Evaluate(query_,
                                std::string_view(iter_->value().data(),
                                                 iter_->value().size()),
                                layout_)) {
      valid_ = true;
      break;
    }

    iter_->Next();
  }
  if (bit_lsm::PerfContext* perf = bit_lsm::GetPerfContext(); perf->enabled)
    perf->memtable_entries += visited;
  if (valid_) return;

  // Propagate an error the underlying iterator stopped on.
  if (!iter_->status().ok()) status_ = iter_->status();
}

SAIMemTableIterator::SAIMemTableIterator(rocksdb::MemTable* mem,
                                                   bit_lsm::BitLSMOptions options,
                                                   bit_lsm::BitLSMQuery query)
    : options_(options), mem_(mem), query_(std::move(query)), iter_(nullptr) {
  assert(mem_ != nullptr);
  ReadOptions ro;
  iter_ = mem_->NewIterator(ro, nullptr, &arena_, nullptr, false);
}

SAIMemTableIterator::~SAIMemTableIterator() {
  // iter_ is allocated in arena_. Destruct, do not delete.
  if (iter_ != nullptr) iter_->~InternalIterator();
}

void SAIMemTableIterator::SeekToFirst() {
  bit_lsm::PerfPhaseScope perf_scope(bit_lsm::kPerfMemtableScan);
  iter_->SeekToFirst();
  FindNextValidEntry();
}

void SAIMemTableIterator::Next() {
  assert(Valid());
  bit_lsm::PerfPhaseScope perf_scope(bit_lsm::kPerfMemtableScan);
  iter_->Next();
  FindNextValidEntry();
}

Slice SAIMemTableIterator::key() const {
  assert(Valid());
  return iter_->key();
}

Slice SAIMemTableIterator::value() const {
  assert(Valid());
  return iter_->value();
}

}  // namespace experiment::sai
