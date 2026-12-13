#pragma once
// On-demand readers over a SAI blob. Same formats as the resident readers in
// sai_trie/sai_postings/sai_cont_index, every field fetched through a
// BlobSource. Mirrors Cassandra's PostingsReader, one 128-posting block at a
// time, and BlockBalancedTreeReader, only the leaves a range overlaps.
// Selected with --index_mode ondemand. sai_test_ondemand.cpp runs both reader
// families over identical bytes.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "blob_source.h"
#include "sai_plan.h"
#include "sai_postings.h"
#include "sai_trie.h"

namespace experiment::sai {

// A failed blob read aborts. The query interface has no status channel and
// a cursor that went !Valid() on error would under-return rows. Term-absent
// and range-empty leave ok() true.
inline void FailIfError(const BlobSource& src) {
  if (!src.ok()) {
    std::fprintf(stderr, "[sai] on-demand index blob read failed; aborting\n");
    std::abort();
  }
}

// Cursors pin their extent with BlobSource::FetchExtent and decode from the
// pinned bytes: a posting list, a boundary leaf's record, the summary array.
// With LocalExtentCap() == 0 FetchExtent returns empty pins and every cursor
// falls back to per-block reads.

// Term lookup over the serialized trie. `trie_off` is the trie area's offset
// within the blob. Returns false when the term is absent or a read failed,
// callers distinguish via src.ok(). One read per node.
bool TrieLookupOnDemand(BlobSource& src, uint32_t trie_off,
                        std::string_view term, TrieEntry& e);

// Posting list cursor. `list_off` is the list's offset within the blob. Pins
// the list as one extent at open and decodes blocks from it. When FetchExtent
// declines it reads one block at a time. `known_extent_len` (0 = unknown)
// makes a cold open one read.
class PostingsCursorOnDemand : public RowCursor {
 public:
  PostingsCursorOnDemand(BlobSource* src, uint32_t list_off,
                         uint32_t known_extent_len = 0);
  // Reports the postings this cursor decoded to the scan profile.
  ~PostingsCursorOnDemand() override;
  bool Valid() const override { return valid_; }
  uint32_t Row() const override { return decoded_[pos_]; }
  void Next() override;
  void AdvanceTo(uint32_t t) override;

 private:
  void LoadBlock(uint32_t block_idx);
  uint32_t SkipU32(uint32_t rel_to_list);  // read within the skip table

  BlobSource* src_;
  uint32_t list_off_;
  uint32_t skip_off_ = 0;
  uint32_t n_ = 0, nblocks_ = 0;
  uint32_t cur_block_ = 0;
  std::vector<uint32_t> decoded_;
  uint64_t decoded_total_ = 0;  // postings decoded over the cursor's life
  std::string scratch_;
  PinnedExtent local_;     // the list, pinned for the cursor's lifetime
  bool local_ok_ = false;  // false -> per-block fallback through src_
  uint32_t pos_ = 0;
  bool valid_ = false;
};

// Numeric attribute reader. The summary array is pinned once at construction.
// OpenCursor pins the interior leaves' postings as one per-range extent and
// gives each boundary leaf, at most the range's two ends, its own window over
// its values|perm|postings record. Records are contiguous, so leaf b's
// postings end where leaf b+1's values begin. The last leaf uses a worst-case
// bound.
class ContReaderOnDemand {
 public:
  ContReaderOnDemand(BlobSource* src, uint32_t region_off);
  uint64_t Estimate(double lo, bool lo_inc, double hi, bool hi_inc);
  std::unique_ptr<RowCursor> OpenCursor(double lo, bool lo_inc, double hi,
                                        bool hi_inc);

 private:
  struct BlockRange {
    uint32_t first_block, last_block;
    bool any;
  };
  BlockRange Overlap(double lo, bool lo_inc, double hi, bool hi_inc);
  double BlockMin(uint32_t b);
  double BlockMax(uint32_t b);
  uint32_t BlockCount(uint32_t b);
  uint32_t ValuesOff(uint32_t b);
  // Block b's 32-byte summary record, from the pinned array when present, else
  // read through the source into `buf`.
  const char* SummaryRec(uint32_t b, std::string& buf);

  BlobSource* src_;
  uint32_t region_off_;
  uint32_t n_blocks_ = 0;
  uint32_t summaries_off_ = 0;
  PinnedExtent summaries_;     // summary array, pinned once
  bool summaries_ok_ = false;  // false -> per-probe fallback through src_
};

// Fact-level entry points reading through a source. `region_off` is the
// attribute-region table from the blob footer, blob-relative offsets.
uint64_t OnDemandEstimate(BlobSource& src,
                          const std::vector<uint32_t>& region_off,
                          const SAIFact& f);
std::unique_ptr<RowCursor> OnDemandOpenCursor(
    BlobSource* src, const std::vector<uint32_t>& region_off,
    const SAIFact& f);

// Owns the blob source its inner cursor reads through. Declared source-first
// so the cursor is destroyed before the source.
class OwningCursorOnDemand : public RowCursor {
 public:
  OwningCursorOnDemand(std::unique_ptr<BlobSource> src,
                       std::unique_ptr<RowCursor> inner)
      : src_(std::move(src)), inner_(std::move(inner)) {}
  bool Valid() const override { return inner_->Valid(); }
  uint32_t Row() const override { return inner_->Row(); }
  void Next() override {
    inner_->Next();
    FailIfError(*src_);
  }
  void AdvanceTo(uint32_t t) override {
    inner_->AdvanceTo(t);
    FailIfError(*src_);
  }

 private:
  std::unique_ptr<BlobSource> src_;
  std::unique_ptr<RowCursor> inner_;
};

}  // namespace experiment::sai
