// Top-level iterator for the SAI baseline, same shape as the embedded
// baseline's EmbeddedIterator.

#include "sai_iterator.h"
#include "sai_value_codec.h"

#include <bit_lsm_query.h>

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <optional>

#include "bit_lsm_option.h"
#include "scan_profile.h"
#include "rocksdb/db.h"
#include "rocksdb/snapshot.h"
#include "table/block_based/block_based_table_reader.h"
#include "table/format.h"

namespace experiment::sai {

using namespace rocksdb;

SAIIterator::SAIIterator(DB* db, ColumnFamilyHandle* cfh,
                         bit_lsm::BitLSMOptions options,
                         bit_lsm::BitLSMQuery query, int intersection_limit)
    : db_(db),
      db_impl_(static_cast<DBImpl*>(db_)),
      cfh_(cfh),
      snapshot_(db_->GetSnapshot()),
      // Default CF only.
      cfd_(db_impl_->GetVersionSet()->GetColumnFamilySet()->GetDefault()),
      sv_(cfd_->GetReferencedSuperVersion(db_impl_)),
      options_(options),
      query_(query),
      intersection_limit_(intersection_limit),
      latest_user_key_added("") {
  options_.read_seqno = snapshot_->GetSequenceNumber();

  // Choose index predicates.
  BuildPlan();

  // Enable the shadow check. Plain values only: a merge operand still needs
  // merging and a blob index is a pointer.
  const bool skippable_value_format =
      cfd_->ioptions().merge_operator == nullptr &&
      !sv_->mutable_cf_options.enable_blob_files;
  if (skippable_value_format) {
    // Settled DB: empty memtables and L0, one non-empty level, every file
    // seqno-zeroed. No candidate can be shadowed.
    const VersionStorageInfo* vsi = sv_->current->storage_info();
    bool above_empty = sv_->mem->NumEntries() == 0 &&
                       sv_->imm->NumNotFlushed() == 0 &&
                       vsi->NumLevelFiles(0) == 0;
    int non_empty_level = -1;
    bool single_level = above_empty;
    for (int level = 1; single_level && level < vsi->num_non_empty_levels();
         ++level) {
      if (vsi->NumLevelFiles(level) == 0) continue;
      if (non_empty_level != -1) single_level = false;
      non_empty_level = level;
    }
    bool all_zeroed = single_level && non_empty_level != -1;
    if (all_zeroed) {
      for (const FileMetaData* f : vsi->LevelFiles(non_empty_level)) {
        if (f->fd.largest_seqno != 0) {
          all_zeroed = false;
          break;
        }
      }
    }
    authoritative_scan_ = all_zeroed;

    // Otherwise check candidates one by one.
    if (!authoritative_scan_) {
      scan_ctx_ = std::make_unique<bit_lsm::ScanContext>(sv_);
      checker_ = std::make_unique<bit_lsm::ShadowChecker>(*scan_ctx_,
                                                          options_.read_seqno);
      check_enabled_ = true;
    }
  }

  smi_ = new SAIMergingIterator(sv_, options_, query_, plan_, check_enabled_);
}

SAIIterator::~SAIIterator() {
  // Opt-in shadow-check report.
  if (std::getenv("EXP_SHADOW_STATS") != nullptr) {
    std::cerr << "[sai shadow] authoritative=" << authoritative_scan_
              << " enabled=" << check_enabled_ << " checked=" << checked_keys_
              << " skipped=" << skipped_keys_ << "\n";
  }

  delete smi_;

  // Release the super version.
  if (sv_->Unref()) {
    db_impl_->mutex()->Lock();
    sv_->Cleanup();
    db_impl_->mutex()->Unlock();
    delete sv_;
  }

  if (snapshot_ != nullptr) db_->ReleaseSnapshot(snapshot_);
}

void SAIIterator::FetchNextBatch(uint32_t batch_size) {
  Status s;

  // Clear the current batch.
  batch_keys_.clear();
  batch_values_.clear();
  batch_cur_idx_ = 0;
  valid_ = false;

  // Failed merge: stop.
  if (!smi_->status().ok()) {
    status_ = smi_->status();
    return;
  }

  // Next batch with at least one row.
  while (batch_keys_.empty() && smi_->Valid()) {
    candidate_keys_.clear();
    candidate_keys_.reserve(batch_size);
    candidate_values_.clear();
    candidate_seqnos_.clear();
    candidate_src_levels_.clear();
    candidate_src_files_.clear();
    candidate_in_file_shadowed_.clear();
    const bool keep_scan_rows = authoritative_scan_ || check_enabled_;
    if (keep_scan_rows) candidate_values_.reserve(batch_size);

    // Collect candidate keys, plus the scan's row and provenance when the check
    // is enabled. The freshness scope below nests inside this one and ends
    // before the ordered merge, where the predicate is evaluated.
    bit_lsm::PerfPhaseScope collect_scope(bit_lsm::kPerfFetchValidate);
    while (smi_->Valid() && candidate_keys_.size() < batch_size) {
      ParsedInternalKey ikey;
      s = rocksdb::ParseInternalKey(smi_->key(), &ikey, false);
      if (s.ok()) {
        // Compared as a Slice so a duplicate costs no copy.
        if (ikey.user_key != Slice(latest_user_key_added)) {
          candidate_keys_.emplace_back(ikey.user_key.data(),
                                       ikey.user_key.size());
          latest_user_key_added.assign(ikey.user_key.data(),
                                       ikey.user_key.size());
          if (keep_scan_rows) {
            // Copied. Advancing smi_ can unpin the block behind it.
            Slice v = smi_->value();
            candidate_values_.emplace_back(v.data(), v.size());
          }
          if (check_enabled_) {
            candidate_seqnos_.push_back(ikey.sequence);
            candidate_src_levels_.push_back(smi_->SourceLevel());
            candidate_src_files_.push_back(smi_->SourceFileNumber());
            candidate_in_file_shadowed_.push_back(
                smi_->SourceHasNewerVersion() ? 1 : 0);
          }
        }
      }
      smi_->Next();
    }
    // Merge error mid-batch. Drop the batch and report it.
    if (!smi_->status().ok()) {
      status_ = smi_->status();
      candidate_keys_.clear();
      batch_keys_.clear();
      batch_values_.clear();
      return;
    }
    if (candidate_keys_.empty()) break;

    // Which candidates need the re-fetch: none on a settled DB, all with the
    // check off.
    std::optional<bit_lsm::PerfPhaseScope> freshness_scope;
    freshness_scope.emplace(bit_lsm::kPerfFreshness);
    dirty_idx_.clear();
    if (authoritative_scan_) {
      // nothing to fetch
    } else if (check_enabled_) {
      for (uint32_t i = 0; i < candidate_keys_.size(); ++i) {
        // In-file shadowing first, it short-circuits the probe.
        if (candidate_in_file_shadowed_[i] ||
            checker_->MayHaveNewerVersion(
                Slice(candidate_keys_[i]), candidate_seqnos_[i],
                candidate_src_levels_[i], candidate_src_files_[i])) {
          dirty_idx_.push_back(i);
        }
      }
      checked_keys_ += candidate_keys_.size();
      skipped_keys_ += candidate_keys_.size() - dirty_idx_.size();
      // Below this skip rate, stop checking for the rest of this iterator.
      constexpr uint64_t kCheckSampleKeys = 4096;
      constexpr uint64_t kMinSkipRatePct = 25;
      if (checked_keys_ >= kCheckSampleKeys &&
          skipped_keys_ * 100 < checked_keys_ * kMinSkipRatePct) {
        check_enabled_ = false;
      }
    } else {
      dirty_idx_.resize(candidate_keys_.size());
      std::iota(dirty_idx_.begin(), dirty_idx_.end(), 0);
    }

    if (bit_lsm::PerfContext* perf = bit_lsm::GetPerfContext(); perf->enabled) {
      perf->freshness_skipped += candidate_keys_.size() - dirty_idx_.size();
      perf->freshness_multiget += dirty_idx_.size();
    }

    // MultiGet the dirty subset.
    std::vector<Slice> candidate_key_slices;
    candidate_key_slices.reserve(dirty_idx_.size());
    for (uint32_t i : dirty_idx_) {
      candidate_key_slices.push_back(Slice(candidate_keys_[i]));
    }
    std::vector<PinnableSlice> pin_values(dirty_idx_.size());
    std::vector<Status> statuses(dirty_idx_.size());
    if (!dirty_idx_.empty()) {
      ReadOptions ro;
      ro.snapshot = snapshot_;
      db_->MultiGet(ro, cfh_, candidate_key_slices.size(),
                    candidate_key_slices.data(), pin_values.data(),
                    statuses.data(), true);
    }

    // Ordered merge. Both branches run SAICodec::Evaluate. Index mode defers
    // the post-filter to this step.
    freshness_scope.reset();
    size_t d = 0;
    for (uint32_t i = 0; i < candidate_keys_.size(); ++i) {
      if (d >= dirty_idx_.size() || dirty_idx_[d] != i) {
        if (SAICodec::Evaluate(query_,
                               std::string_view(candidate_values_[i].data(),
                                                candidate_values_[i].size()),
                               layout_)) {
          batch_keys_.push_back(std::move(candidate_keys_[i]));
          batch_values_.push_back(std::move(candidate_values_[i]));
        }
        continue;
      }
      const size_t j = d++;
      // NotFound means the row was shadowed or deleted since the index read.
      // Any other failure drops the batch.
      if (!statuses[j].ok()) {
        if (statuses[j].IsNotFound()) continue;
        status_ = statuses[j];
        candidate_keys_.clear();
        batch_keys_.clear();
        batch_values_.clear();
        return;
      }

      if (SAICodec::Evaluate(
              query_,
              std::string_view(pin_values[j].data(), pin_values[j].size()),
              layout_)) {
        batch_keys_.push_back(std::move(candidate_keys_[i]));
        batch_values_.push_back(pin_values[j].ToString());
      }
    }
  }

  if (!batch_keys_.empty()) valid_ = true;
}

void SAIIterator::SeekToFirst() {
  {
    bit_lsm::PerfPhaseScope perf_scope(bit_lsm::kPerfFetchValidate);
    smi_->SeekToFirst();
  }
  latest_user_key_added.clear();

  FetchNextBatch(1024);
}

void SAIIterator::Next() {
  assert(Valid());

  batch_cur_idx_++;

  if (batch_cur_idx_ >= batch_keys_.size()) {
    FetchNextBatch(1024);
  }
}

Slice SAIIterator::key() const {
  assert(Valid());
  return batch_keys_[batch_cur_idx_];
}

Slice SAIIterator::value() const {
  assert(Valid());
  return batch_values_[batch_cur_idx_];
}

// Conjunction heuristic. A predicate's cardinality is the sum of its
// per-SSTable posting counts. Only the `limit` most selective are
// intersected. Memtables are not ranked. Counts come from inline metadata.
void SAIIterator::BuildPlan() {
  bit_lsm::PerfPhaseScope perf_scope(kPhaseIndexRank);
  std::vector<SAIFact> facts = ExtractFacts(query_, options_);
  if (facts.empty()) {
    plan_.full_scan = true;
    return;
  }
  // Ranking pass. Sum estimates over every live SSTable's SAIIndexReader.
  TableCache* tc = cfd_->table_cache();
  const VersionStorageInfo* vsi = sv_->current->storage_info();
  const InternalKeyComparator* icmp = vsi->InternalComparator();
  TableCache::CacheInterface cache_interface = tc->get_cache();
  for (int level = 0; level < vsi->num_non_empty_levels(); ++level) {
    for (FileMetaData* meta : vsi->LevelFiles(level)) {
      TableCache::TypedHandle* handle = nullptr;
      Status s = tc->FindTable(ReadOptions(), *cfd_->soptions(), *icmp, *meta,
                               &handle, sv_->mutable_cf_options);
      if (!s.ok()) continue;  // unreadable table contributes nothing
      auto* bbt = static_cast<BlockBasedTable*>(cache_interface.Value(handle));
      // Pins the SAI entry for this iteration only.
      CachableEntry<Block_kUserDefinedIndex> udi_entry;
      Status udi_s = bbt->GetUserDefinedIndexReader(ReadOptions(), &udi_entry);
      if (!udi_s.ok()) {
        // The file contributes nothing to the ranking. The scan still visits it
        // and reports the failure.
        cache_interface.Release(handle);
        continue;
      }
      auto* idx = static_cast<SAIIndexReader*>(udi_entry.GetValue()->reader());
      for (auto& f : facts) f.est += idx->Estimate(f);
      cache_interface.Release(handle);
    }
  }
  const std::vector<uint32_t> keep = ChooseTopK(facts, intersection_limit_);
  plan_.chosen.clear();
  for (uint32_t k : keep) plan_.chosen.push_back(facts[k]);
  plan_.full_scan = false;
}

}  // namespace experiment::sai
