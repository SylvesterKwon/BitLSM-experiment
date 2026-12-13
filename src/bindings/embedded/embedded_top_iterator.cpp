// Corresponds to BitLSM's BitLSMIterator.

#include "embedded_iterator.h"
#include "embedded_value_codec.h"

#include <bit_lsm_query.h>

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>

#include "bit_lsm_option.h"
#include "scan_profile.h"
#include "rocksdb/db.h"
#include "rocksdb/snapshot.h"

namespace experiment::embedded {

using namespace rocksdb;

EmbeddedIterator::EmbeddedIterator(DB* db, ColumnFamilyHandle* cfh,
                                   bit_lsm::BitLSMOptions options,
                                   bit_lsm::BitLSMQuery query)
    : db_(db),
      db_impl_(static_cast<DBImpl*>(db_)),
      cfh_(cfh),
      snapshot_(db_->GetSnapshot()),
      // Default CF only.
      cfd_(db_impl_->GetVersionSet()->GetColumnFamilySet()->GetDefault()),
      sv_(cfd_->GetReferencedSuperVersion(db_impl_)),
      options_(options),
      query_(query),
      latest_user_key_added("") {
  options_.read_seqno = snapshot_->GetSequenceNumber();

  // The shadow check works only for inline values. Merge operands and blob
  // indexes need MultiGet to resolve.
  const bool skippable_value_format =
      cfd_->ioptions().merge_operator == nullptr &&
      !sv_->mutable_cf_options.enable_blob_files;
  if (skippable_value_format) {
    // Authoritative scan. Empty memtables and L0, one non-empty level, and
    // every file seqno-zeroed mean no candidate has a newer version. RocksDB
    // zeroes seqnos only when one visible version remains.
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

    if (!authoritative_scan_) {
      scan_ctx_ = std::make_unique<bit_lsm::ScanContext>(sv_);
      checker_ = std::make_unique<bit_lsm::ShadowChecker>(*scan_ctx_,
                                                          options_.read_seqno);
      check_enabled_ = true;
    }
  }

  smi_ = new EmbeddedMergingIterator(sv_, options_, query_, check_enabled_);
}

EmbeddedIterator::~EmbeddedIterator() {
  // With EXP_SHADOW_STATS set, print the shadow-check skip rate at teardown.
  if (std::getenv("EXP_SHADOW_STATS") != nullptr) {
    std::cerr << "[embedded shadow] authoritative=" << authoritative_scan_
              << " enabled=" << check_enabled_ << " checked=" << checked_keys_
              << " skipped=" << skipped_keys_ << "\n";
  }

  delete smi_;

  if (sv_->Unref()) {
    db_impl_->mutex()->Lock();
    sv_->Cleanup();
    db_impl_->mutex()->Unlock();
    delete sv_;
  }

  if (snapshot_ != nullptr) db_->ReleaseSnapshot(snapshot_);
}

void EmbeddedIterator::FetchNextBatch(uint32_t batch_size) {
  Status s;

  batch_keys_.clear();
  batch_values_.clear();
  batch_cur_idx_ = 0;
  valid_ = false;

  // Do not scan on top of a failed merge.
  if (!smi_->status().ok()) {
    status_ = smi_->status();
    return;
  }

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

    // Candidate keys plus, with the check enabled, their scan rows and
    // provenance. The freshness scope below nests inside this one.
    bit_lsm::PerfPhaseScope collect_scope(bit_lsm::kPerfFetchValidate);
    while (smi_->Valid() && candidate_keys_.size() < batch_size) {
      ParsedInternalKey ikey;
      s = rocksdb::ParseInternalKey(smi_->key(), &ikey, false);
      if (s.ok()) {
        // Compared as a Slice, no copy.
        if (ikey.user_key != Slice(latest_user_key_added)) {
          candidate_keys_.emplace_back(ikey.user_key.data(),
                                       ikey.user_key.size());
          latest_user_key_added.assign(ikey.user_key.data(),
                                       ikey.user_key.size());
          if (keep_scan_rows) {
            // Copied. Advancing smi_ can unpin the block this value points into.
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
    // A merge error mid-batch. Drop the partial batch and report it.
    if (!smi_->status().ok()) {
      status_ = smi_->status();
      candidate_keys_.clear();
      batch_keys_.clear();
      batch_values_.clear();
      return;
    }
    if (candidate_keys_.empty()) break;

    // Authoritative scan. The scan rows are the result.
    if (authoritative_scan_) {
      if (bit_lsm::PerfContext* perf = bit_lsm::GetPerfContext(); perf->enabled)
        perf->freshness_skipped += candidate_keys_.size();
      batch_keys_.swap(candidate_keys_);
      batch_values_.swap(candidate_values_);
      continue;
    }

    // Which candidates need the re-fetch. All of them with the check off.
    bit_lsm::PerfPhaseScope freshness_scope(bit_lsm::kPerfFreshness);
    dirty_idx_.clear();
    if (check_enabled_) {
      for (uint32_t i = 0; i < candidate_keys_.size(); ++i) {
        // In-file shadowing first, it short-circuits the probes.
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

    // Ordered merge. Clean keys keep their scan row, dirty keys take the
    // MultiGet result.
    size_t d = 0;
    for (uint32_t i = 0; i < candidate_keys_.size(); ++i) {
      if (d >= dirty_idx_.size() || dirty_idx_[d] != i) {
        batch_keys_.push_back(std::move(candidate_keys_[i]));
        batch_values_.push_back(std::move(candidate_values_[i]));
        continue;
      }
      const size_t j = d++;
      // NotFound is expected, the row was deleted or shadowed since the scan.
      // Any other error drops the batch and is reported.
      if (!statuses[j].ok()) {
        if (statuses[j].IsNotFound()) continue;
        status_ = statuses[j];
        candidate_keys_.clear();
        batch_keys_.clear();
        batch_values_.clear();
        return;
      }

      if (EmbeddedCodec::Evaluate(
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

void EmbeddedIterator::SeekToFirst() {
  {
    bit_lsm::PerfPhaseScope perf_scope(bit_lsm::kPerfFetchValidate);
    smi_->SeekToFirst();
  }
  latest_user_key_added.clear();

  FetchNextBatch(1024);
}

void EmbeddedIterator::Next() {
  assert(Valid());

  batch_cur_idx_++;

  if (batch_cur_idx_ >= batch_keys_.size()) {
    FetchNextBatch(1024);
  }
}

Slice EmbeddedIterator::key() const {
  assert(Valid());
  return batch_keys_[batch_cur_idx_];
}

Slice EmbeddedIterator::value() const {
  assert(Valid());
  return batch_values_[batch_cur_idx_];
}

}  // namespace experiment::embedded
