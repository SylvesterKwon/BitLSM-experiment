// Corresponds to BitLSM's SABITableIterator, data-block iterator mechanics
// included.

#include <bit_lsm_query.h>

#include <cstdint>
#include <iostream>
#include <limits>

#include "rocksdb/options.h"
#include "table/block_based/block.h"
#include "table/format.h"
#define TEST_CACHE_LINE_SIZE \
  64  // needed to include block_based_table_reader.h with other internal headers

#include "embedded_iterator.h"
#include "scan_profile.h"
#include "embedded_value_codec.h"
#include "embedded_bloom.h"
#include "embedded_index.h"
#include "table/block_based/block_based_table_reader.h"
#include "table/block_based/block_based_table_reader_impl.h"  // NewDataBlockIterator<> definition
#include "util/coding.h"  // RocksDB internal: DecodeFixed32/DecodeFixed64

namespace experiment::embedded {

using namespace rocksdb;

static double U2D(uint64_t u) {
  double d;
  std::memcpy(&d, &u, sizeof(double));
  return d;
}

EmbeddedTableIterator::EmbeddedTableIterator(BlockBasedTable* bbt,
                                             bit_lsm::BitLSMOptions options,
                                             bit_lsm::BitLSMQuery query,
                                             bool track_source_versions,
                                             int source_level,
                                             uint64_t file_number,
                                             bool source_has_range_del)
    : options_(std::move(options)),
      bbt_(bbt),
      query_(std::move(query)),
      block_prefetcher_(
          /*compaction_readahead_size=*/0,
          bbt->get_rep()->table_options.initial_auto_readahead_size),
      track_source_versions_(track_source_versions),
      source_level_(source_level),
      file_number_(file_number),
      source_has_range_del_(source_has_range_del),
      prefetch_queue_(bbt, options_.scan_prefetch_depth) {
  bit_lsm::PerfPhaseScope perf_scope(bit_lsm::kPerfIndexEval);
  // Pins the index entry for this iterator's lifetime, see udi_entry_.
  Status s = bbt_->GetUserDefinedIndexReader(ReadOptions(), &udi_entry_);
  if (!s.ok()) {
    // Fatal, NotFound included. There is no fallback scan for an SST without
    // an index block.
    std::cerr << "Failed to load embedded index: " << s.ToString() << "\n";
    status_ = s;
    return;  // stays !Valid(), SeekToFirst is a no-op
  }
  idx_ = static_cast<EmbeddedIndexReader*>(udi_entry_.GetValue()->reader());

  SelectCandidateBlocks();
}

EmbeddedTableIterator::~EmbeddedTableIterator() {
  // Free the candidate block list under the index phase.
  bit_lsm::PerfPhaseScope perf_scope(bit_lsm::kPerfIndexEval);
  std::vector<rocksdb::BlockHandle>().swap(candidate_blocks_);
}

void EmbeddedTableIterator::SelectCandidateBlocks() {
  candidate_blocks_.clear();

  // Pruning facts come only from single-condition clauses. OR clauses are
  // enforced by the recheck in LoadNextBlock.
  struct CatFact {
    uint32_t attr_idx;
    std::string value;
  };
  struct ContFact {
    uint32_t attr_idx;
    uint32_t cont_ordinal;
    double lo;
    bool lo_inc;
    double hi;
    bool hi_inc;
  };
  std::vector<CatFact> cat_facts;
  std::vector<ContFact> cont_facts;

  const double NEG_INF = -std::numeric_limits<double>::infinity();
  const double POS_INF = std::numeric_limits<double>::infinity();

  auto find_cont = [&](uint32_t attr_idx) -> ContFact* {
    for (auto& f : cont_facts)
      if (f.attr_idx == attr_idx) return &f;
    return nullptr;
  };
  // cont_ordinal = number of continuous attrs before attr_idx, the builder's
  // Section D order.
  auto cont_ordinal_of = [&](uint32_t attr_idx) -> uint32_t {
    uint32_t ord = 0;
    for (uint32_t i = 0; i < attr_idx; ++i)
      if (options_.attr_specs[i].index_type == bit_lsm::IndexType::kRange) ++ord;
    return ord;
  };

  for (const auto& clause : query_.clause_groups) {
    if (clause.size() != 1) continue;
    const bit_lsm::QueryCondition& c = clause[0];
    if (c.attr_idx >= options_.attr_specs.size()) continue;
    if (options_.attr_specs[c.attr_idx].index_type == bit_lsm::IndexType::kEquality) {
      if (c.op != bit_lsm::CompareOp::EQUAL) continue;
      cat_facts.push_back({c.attr_idx, std::get<std::string>(c.value)});
    } else {
      // Coalesce into one [lo, hi] per attr.
      double v = std::get<double>(c.value);
      ContFact* f = find_cont(c.attr_idx);
      if (f == nullptr) {
        cont_facts.push_back({c.attr_idx, cont_ordinal_of(c.attr_idx), NEG_INF,
                              true, POS_INF, true});
        f = &cont_facts.back();
      }
      switch (c.op) {
        case bit_lsm::CompareOp::EQUAL:
          f->lo = v;
          f->lo_inc = true;
          f->hi = v;
          f->hi_inc = true;
          break;
        case bit_lsm::CompareOp::GREATER_EQUAL:
          f->lo = v;
          f->lo_inc = true;
          break;
        case bit_lsm::CompareOp::GREATER:
          f->lo = v;
          f->lo_inc = false;
          break;
        case bit_lsm::CompareOp::LESS_EQUAL:
          f->hi = v;
          f->hi_inc = true;
          break;
        case bit_lsm::CompareOp::LESS:
          f->hi = v;
          f->hi_inc = false;
          break;
      }
    }
  }

  // File-level zone map. A miss on any continuous fact rules out the file.
  for (const auto& f : cont_facts) {
    if (!idx_->FileZoneOverlaps(f.cont_ordinal, f.lo, f.lo_inc, f.hi,
                                f.hi_inc)) {
      return;
    }
  }

  // Ondemand mode pins the Section C span through one WindowBlobSource and
  // reads each block's region out of it. LocalExtentCap() == 0
  // (EXP_SAI_LOCAL_EXTENT_MB=0) reads per block.
  const uint32_t B = static_cast<uint32_t>(idx_->block_handles.size());
  std::unique_ptr<BlobSource> src;
  std::unique_ptr<WindowBlobSource> win;
  BlobSource* rd = nullptr;
  std::string region_scratch;
  if (idx_->MetadataOnly()) {
    src = idx_->MakeBlobSource();
    rd = src.get();
    if (B > 0) {
      const uint32_t c_begin = idx_->SectionCBegin();
      const uint32_t c_len = idx_->SectionCEnd() - c_begin;
      if (LocalExtentCap() != 0) {
        win = std::make_unique<WindowBlobSource>(src.get(), c_begin, c_len);
        if (!win->ok()) {
          status_ = Status::IOError(
              "EmbeddedTableIterator: ondemand Section C span read failed");
          candidate_blocks_.clear();
          return;
        }
        rd = win.get();
      }
    }
  }

  for (uint32_t bi = 0; bi < B; ++bi) {
    size_t region_len = 0;
    const char* region =
        rd ? idx_->ReadBlockFilterRegion(bi, *rd, region_scratch, region_len)
           : idx_->BlockFilterRegion(bi, region_len);
    if (rd && !rd->ok()) {
      // Stop before interpreting the region. A failed read leaves stale scratch
      // bytes.
      status_ = Status::IOError(
          "EmbeddedTableIterator: ondemand filter-region read failed");
      candidate_blocks_.clear();
      return;
    }
    const char* p = region;

    bool block_ok = true;
    // Walk attrs in index order. The read cursor advances for every attr, fact
    // or not.
    for (uint32_t ai = 0; ai < options_.attr_specs.size() && block_ok; ++ai) {
      if (options_.attr_specs[ai].index_type == bit_lsm::IndexType::kEquality) {
        // [u32 nbits][ceil(nbits/8) bytes]
        uint32_t nbits = DecodeFixed32(p);
        p += sizeof(uint32_t);
        const char* bloom_bytes = p;
        uint32_t nbytes = (nbits + 7) / 8;
        p += nbytes;
        for (const auto& cf : cat_facts) {
          if (cf.attr_idx != ai) continue;
          if (!BloomMaybe(bloom_bytes, nbits, idx_->bloom_bits, cf.value)) {
            block_ok = false;
            break;
          }
        }
      } else {
        // [u64 min_bits][u64 max_bits]
        double mn = U2D(DecodeFixed64(p));
        p += sizeof(uint64_t);
        double mx = U2D(DecodeFixed64(p));
        p += sizeof(uint64_t);
        ZoneMap z{mn, mx};
        for (const auto& cf : cont_facts) {
          if (cf.attr_idx != ai) continue;
          if (!z.overlaps(cf.lo, cf.lo_inc, cf.hi, cf.hi_inc)) {
            block_ok = false;
            break;
          }
        }
      }
    }
    (void)region_len;  // length is implied by the index-order walk.

    if (block_ok) {
      BlockHandle bh;
      bh.set_offset(idx_->block_handles[bi].offset);
      bh.set_size(idx_->block_handles[bi].size);
      candidate_blocks_.push_back(bh);
    }
  }

  prefetch_targets_.reserve(candidate_blocks_.size());
  for (size_t i = 0; i < candidate_blocks_.size(); ++i)
    prefetch_targets_.push_back({static_cast<uint32_t>(i), candidate_blocks_[i]});
  prefetch_queue_.Prepare(&prefetch_targets_);
}

void EmbeddedTableIterator::LoadNextBlock() {
  while (true) {
    ++cur_block_idx_;
    if (cur_block_idx_ >= static_cast<int32_t>(candidate_blocks_.size())) {
      valid_ = false;
      return;
    }

    keys_buf_.clear();
    values_buf_.clear();
    shadowed_buf_.clear();

    Status s;
    ReadOptions read_options;
    // Prefetched by the queue, or else RocksDB's implicit ramp.
    FilePrefetchBuffer* prefetch_buffer =
        prefetch_queue_.BufferFor(static_cast<size_t>(cur_block_idx_));
    if (prefetch_buffer == nullptr) {
      block_prefetcher_.PrefetchIfNeeded(
          bbt_->get_rep(), candidate_blocks_[cur_block_idx_],
          read_options.readahead_size,
          /*is_for_compaction=*/false, /*no_sequential_checking=*/false,
          read_options, /*readaheadsize_cb=*/nullptr,
          /*is_async_io_prefetch=*/false);
      prefetch_buffer = block_prefetcher_.prefetch_buffer();
    }
    DataBlockIter* new_biter = bbt_->NewDataBlockIterator<DataBlockIter>(
        read_options, candidate_blocks_[cur_block_idx_], nullptr,
        BlockType::kData, nullptr, nullptr, prefetch_buffer,
        false, false, s, true);
    biter_.reset(new_biter);  // unpins the previously held block
    if (!s.ok()) {
      // Stop and propagate.
      status_ = s;
      valid_ = false;
      return;
    }

    // prev_known resets per block. The first entry's predecessor is in the
    // previous block, which pruning may have skipped.
    bool prev_known = false;
    uint64_t block_rows = 0;
    for (biter_->SeekToFirst(); biter_->Valid(); biter_->Next()) {
      ++block_rows;
      ParsedInternalKey ikey;
      Status ps = rocksdb::ParseInternalKey(biter_->key(), &ikey, false);
      if (!ps.ok()) {
        prev_known = false;  // an unparsable entry breaks the adjacency chain
        continue;
      }
      // Keys sort by user key asc, seqno desc. A preceding entry with the same
      // user key makes this an older version. Unknown counts as shadowed.
      bool in_file_shadowed = true;
      if (track_source_versions_) {
        in_file_shadowed =
            !prev_known || rocksdb::Slice(prev_user_key_) == ikey.user_key;
        prev_user_key_.assign(ikey.user_key.data(), ikey.user_key.size());
        prev_known = true;
      }
      // MVCC filtering.
      if (ikey.sequence > options_.read_seqno) continue;
      if (ikey.type == rocksdb::kTypeDeletion ||
          ikey.type == rocksdb::kTypeSingleDeletion)
        continue;
      // Recheck of the full query. This enforces OR clauses.
      if (EmbeddedCodec::Evaluate(
              query_,
              std::string_view(biter_->value().data(), biter_->value().size()),
              layout_)) {
        PinnableSlice k;
        k.PinSelf(biter_->key());  // key is delta-encoded, copy it
        PinnableSlice v;
        v.PinSlice(biter_->value(), nullptr);  // pinned while biter_ is alive
        keys_buf_.push_back(std::move(k));
        values_buf_.push_back(std::move(v));
        if (track_source_versions_)
          shadowed_buf_.push_back(in_file_shadowed ? 1 : 0);
      }
    }

    if (bit_lsm::PerfContext* perf = bit_lsm::GetPerfContext(); perf->enabled)
      perf->candidates += block_rows;

    if (!keys_buf_.empty()) {
      buf_idx_ = 0;
      valid_ = true;
      return;
    }
  }
}

void EmbeddedTableIterator::GetReadaheadState(
    ReadaheadFileInfo* readahead_file_info) {
  if (block_prefetcher_.prefetch_buffer() != nullptr) {
    block_prefetcher_.prefetch_buffer()->GetReadaheadState(
        &(readahead_file_info->data_block_readahead_info));
  }
}

void EmbeddedTableIterator::SetReadaheadState(
    ReadaheadFileInfo* readahead_file_info) {
  // readahead_size == 0 means no prior file built a buffer. Applying it would
  // disable auto-readahead for this file.
  if (readahead_file_info->data_block_readahead_info.readahead_size > 0) {
    block_prefetcher_.SetReadaheadState(
        &(readahead_file_info->data_block_readahead_info));
  }
}

void EmbeddedTableIterator::SeekToFirst() {
  // Sticky failure. A scan that already lost data stays failed.
  if (!status_.ok()) {
    valid_ = false;
    return;
  }
  // The index block failed to load in the constructor. Nothing to scan.
  if (idx_ == nullptr) {
    valid_ = false;
    return;
  }
  cur_block_idx_ = -1;
  buf_idx_ = 0;
  keys_buf_.clear();
  values_buf_.clear();
  valid_ = false;
  LoadNextBlock();
}

void EmbeddedTableIterator::Next() {
  assert(valid_);
  ++buf_idx_;
  if (buf_idx_ >= static_cast<int32_t>(keys_buf_.size())) {
    valid_ = false;
    LoadNextBlock();
  }
}

Slice EmbeddedTableIterator::key() const {
  assert(Valid());
  return keys_buf_[buf_idx_];
}

Slice EmbeddedTableIterator::value() const {
  assert(Valid());
  return values_buf_[buf_idx_];
}

}  // namespace experiment::embedded
