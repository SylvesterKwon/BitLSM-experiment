#include "sai_ondemand.h"
#include "scan_profile.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <queue>

#include "sai_coding.h"

namespace experiment::sai {

namespace {
// Largest a serialized posting block can be: first rowId, the bits-per-value
// byte, and 127 deltas of at most 32 bits each.
constexpr uint32_t kMaxPostingBlockBytes = 4 + 1 + (127 * 32 + 7) / 8;
// Summary record: [f64 min][f64 max][u32 count][u32 values_off][u32 perm_off]
// [u32 postings_off].
constexpr uint32_t kSummaryBytes = 32;
}  // namespace

bool TrieLookupOnDemand(BlobSource& src, uint32_t trie_off,
                        std::string_view term, TrieEntry& e) {
  std::string buf;
  uint32_t node = trie_off + src.U32(trie_off);  // root
  for (unsigned char b : term) {
    const bool has_value = (src.Read(node, 1, buf)[0] & 1) != 0;
    // Skip the node's value to reach its child list.
    const uint32_t child_list = node + 1 + (has_value ? 8 : 0);
    const uint16_t nch = src.U16(child_list);
    if (nch == 0) return false;
    // Child list: sorted (byte, u32 offset) pairs, 5 bytes each.
    const char* children = src.Read(child_list + 2, nch * 5, buf);
    if (!src.ok()) return false;
    const char* found = nullptr;
    for (uint16_t i = 0; i < nch; ++i) {
      const uint8_t cb = static_cast<uint8_t>(children[i * 5]);
      if (cb == b) {
        found = children + i * 5 + 1;
        break;
      }
      if (cb > b) break;
    }
    if (!found) return false;
    node = trie_off + GetU32(found);
  }
  const char* leaf = src.Read(node, 9, buf);
  if (!src.ok() || (leaf[0] & 1) == 0) return false;
  e.postings_off = GetU32(leaf + 1);
  e.count = GetU32(leaf + 5);
  return true;
}

PostingsCursorOnDemand::PostingsCursorOnDemand(BlobSource* src,
                                               uint32_t list_off,
                                               uint32_t known_extent_len)
    : src_(src), list_off_(list_off) {
  skip_off_ = list_off_ + 8;
  if (known_extent_len != 0) {
    // Caller-bounded extent. Fetch first and decode the header from the pinned
    // bytes, one read on a cold open.
    local_ = src_->FetchExtent(list_off_,
                               src_->Clamp(list_off_, known_extent_len));
    if (!src_->ok()) return;
    if (local_.size() >= 8) {
      local_ok_ = true;
      n_ = GetU32(local_.data());
      nblocks_ = GetU32(local_.data() + 4);
      if (n_ == 0) return;
      LoadBlock(0);
      valid_ = src_->ok();
      return;
    }
    local_.Release();  // empty pin under cap 0, per-block fallback below
  }
  std::string buf;
  const char* head = src_->Read(list_off_, 8, buf);
  if (!src_->ok()) return;
  n_ = GetU32(head);
  nblocks_ = GetU32(head + 4);
  if (n_ == 0) return;
  // No caller bound. The extent runs to the last block's offset plus one
  // worst-case block, clamped to the end of the blob.
  const uint32_t last_rel = src_->U32(skip_off_ + (nblocks_ - 1) * 8);
  if (!src_->ok()) return;
  const uint64_t extent =
      static_cast<uint64_t>(last_rel) + kMaxPostingBlockBytes;
  if (AsyncPageBatch()) {
    // Page-granular mode reads every page of this list. Submit the extent now.
    const BlobRange r{list_off_,
                      src_->Clamp(list_off_, static_cast<uint32_t>(extent))};
    src_->PrefetchRanges(&r, 1);
  }
  local_ = src_->FetchExtent(
      list_off_, src_->Clamp(list_off_, static_cast<uint32_t>(extent)));
  if (!src_->ok()) return;
  local_ok_ = local_.data() != nullptr;
  LoadBlock(0);
  valid_ = src_->ok();
}

PostingsCursorOnDemand::~PostingsCursorOnDemand() {
  if (bit_lsm::PerfContext* perf = bit_lsm::GetPerfContext(); perf->enabled)
    perf->index_units += decoded_total_;
}

uint32_t PostingsCursorOnDemand::SkipU32(uint32_t rel_to_list) {
  // local_.data() serves both pin kinds, cache entry or owned buffer.
  return local_ok_ ? GetU32(local_.data() + rel_to_list)
                   : src_->U32(list_off_ + rel_to_list);
}

void PostingsCursorOnDemand::LoadBlock(uint32_t block_idx) {
  cur_block_ = block_idx;
  const uint32_t rel_off = SkipU32(8 + block_idx * 8);
  const uint32_t lo = block_idx * kPostingsBlockSize;
  const uint32_t cnt = std::min(n_, lo + kPostingsBlockSize) - lo;
  const char* p;
  if (local_ok_) {
    p = local_.data() + rel_off;  // the pinned extent holds the list
  } else {
    // Per-block fallback. The encoded length depends on the block's bpv, so
    // read the worst case and let the source clamp it to the end of the blob.
    const uint32_t block_off = list_off_ + rel_off;
    p = src_->Read(block_off, src_->Clamp(block_off, kMaxPostingBlockBytes),
                   scratch_);
  }
  if (!src_->ok()) {
    valid_ = false;
    return;
  }
  decoded_total_ += cnt;
  decoded_.resize(cnt);
  decoded_[0] = GetU32(p);
  p += 4;
  const uint8_t bpv = static_cast<uint8_t>(*p);
  ++p;
  uint64_t acc = 0;
  uint32_t acc_bits = 0;
  const uint32_t mask_bits = bpv;
  for (uint32_t i = 1; i < cnt; ++i) {
    while (acc_bits < mask_bits) {
      acc |= static_cast<uint64_t>(static_cast<uint8_t>(*p)) << acc_bits;
      ++p;
      acc_bits += 8;
    }
    const uint32_t d = static_cast<uint32_t>(acc & ((1ull << mask_bits) - 1));
    acc >>= mask_bits;
    acc_bits -= mask_bits;
    decoded_[i] = decoded_[i - 1] + d;
  }
  pos_ = 0;
}

void PostingsCursorOnDemand::Next() {
  ++pos_;
  if (pos_ < decoded_.size()) return;
  if (cur_block_ + 1 < nblocks_) {
    LoadBlock(cur_block_ + 1);
    valid_ = src_->ok();
  } else {
    valid_ = false;
  }
}

void PostingsCursorOnDemand::AdvanceTo(uint32_t t) {
  if (!valid_ || Row() >= t) return;
  // Walk the skip table for the first block whose max reaches t.
  uint32_t b = cur_block_;
  while (b < nblocks_ && SkipU32(8 + b * 8 + 4) < t) ++b;
  if (b >= nblocks_ || !src_->ok()) {
    valid_ = false;
    return;
  }
  if (b != cur_block_) {
    LoadBlock(b);
    if (!src_->ok()) {
      valid_ = false;
      return;
    }
    pos_ = 0;
  }
  auto it = std::lower_bound(decoded_.begin() + pos_, decoded_.end(), t);
  pos_ = static_cast<uint32_t>(it - decoded_.begin());
}

ContReaderOnDemand::ContReaderOnDemand(BlobSource* src, uint32_t region_off)
    : src_(src), region_off_(region_off) {
  n_blocks_ = src_->U32(region_off_);
  summaries_off_ = region_off_ + 4;
  // Pin the summary array as one extent. The uint32 guard keeps the Clamp cast
  // in range. A truncated blob stays on the per-probe path.
  const uint64_t want = static_cast<uint64_t>(n_blocks_) * kSummaryBytes;
  if (src_->ok() && n_blocks_ > 0 &&
      want <= std::numeric_limits<uint32_t>::max() &&
      src_->Clamp(summaries_off_, static_cast<uint32_t>(want)) == want) {
    summaries_ =
        src_->FetchExtent(summaries_off_, static_cast<uint32_t>(want));
    summaries_ok_ = summaries_.data() != nullptr;
    if (!summaries_ok_ && AsyncPageBatch()) {
      // Cap 0. Overlap() and the leaf walk probe the array through the source,
      // so submit it as one batch.
      const BlobRange r{summaries_off_, static_cast<uint32_t>(want)};
      src_->PrefetchRanges(&r, 1);
    }
  }
}

double ContReaderOnDemand::BlockMin(uint32_t b) {
  return summaries_ok_ ? GetF64(summaries_.data() + b * kSummaryBytes)
                       : src_->F64(summaries_off_ + b * kSummaryBytes);
}
double ContReaderOnDemand::BlockMax(uint32_t b) {
  return summaries_ok_ ? GetF64(summaries_.data() + b * kSummaryBytes + 8)
                       : src_->F64(summaries_off_ + b * kSummaryBytes + 8);
}
uint32_t ContReaderOnDemand::BlockCount(uint32_t b) {
  return summaries_ok_ ? GetU32(summaries_.data() + b * kSummaryBytes + 16)
                       : src_->U32(summaries_off_ + b * kSummaryBytes + 16);
}
uint32_t ContReaderOnDemand::ValuesOff(uint32_t b) {
  return summaries_ok_ ? GetU32(summaries_.data() + b * kSummaryBytes + 20)
                       : src_->U32(summaries_off_ + b * kSummaryBytes + 20);
}
const char* ContReaderOnDemand::SummaryRec(uint32_t b, std::string& buf) {
  if (summaries_ok_) return summaries_.data() + b * kSummaryBytes;
  return src_->Read(summaries_off_ + b * kSummaryBytes, kSummaryBytes, buf);
}

ContReaderOnDemand::BlockRange ContReaderOnDemand::Overlap(double lo,
                                                           bool lo_inc,
                                                           double hi,
                                                           bool hi_inc) {
  BlockRange r{0, 0, false};
  if (n_blocks_ == 0) return r;
  auto block_overlaps = [&](uint32_t b) {
    const double mn = BlockMin(b), mx = BlockMax(b);
    const bool below = lo_inc ? (mx < lo) : (mx <= lo);
    const bool above = hi_inc ? (mn > hi) : (mn >= hi);
    return !(below || above);
  };
  uint32_t f = 0;
  while (f < n_blocks_ && !block_overlaps(f)) ++f;
  if (f == n_blocks_) return r;
  uint32_t l = n_blocks_ - 1;
  // Terminates because f exists, unless a read that succeeded in the forward
  // scan now fails. The l == 0 guard turns that into no match.
  while (!block_overlaps(l)) {
    if (l == 0) return r;
    --l;
  }
  r = {f, l, true};
  return r;
}

uint64_t ContReaderOnDemand::Estimate(double lo, bool lo_inc, double hi,
                                      bool hi_inc) {
  const BlockRange br = Overlap(lo, lo_inc, hi, hi_inc);
  if (!br.any) return 0;
  uint64_t sum = 0;
  for (uint32_t b = br.first_block; b <= br.last_block; ++b) sum += BlockCount(b);
  return sum;  // upper bound, boundary blocks fully counted
}

namespace {
// One leaf's rows. Interior: all postings. Boundary: the in-range ones.
// `srec` is the leaf's 32-byte summary record. For a boundary leaf `src` is
// normally a WindowBlobSource pinning the leaf's record.
class BlockCursorOnDemand : public RowCursor {
 public:
  BlockCursorOnDemand(BlobSource* src, uint32_t region_off, const char* srec,
                      double lo, bool lo_inc, double hi, bool hi_inc,
                      bool boundary, uint32_t postings_extent_len) {
    const uint32_t cnt = GetU32(srec + 16);
    const uint32_t values_off = region_off + GetU32(srec + 20);
    const uint32_t perm_off = region_off + GetU32(srec + 24);
    const uint32_t postings_off = region_off + GetU32(srec + 28);

    PostingsCursorOnDemand pc(src, postings_off, postings_extent_len);
    if (!boundary) {
      rows_.reserve(cnt);
      while (pc.Valid()) {
        rows_.push_back(pc.Row());
        pc.Next();
      }
      return;
    }
    // Binary search the value-sorted array for the in-range positions [a, b).
    auto val = [&](uint32_t i) { return src->F64(values_off + i * 8); };
    uint32_t a = 0, b = cnt;
    {
      uint32_t loi = 0, hii = cnt;
      while (loi < hii) {
        uint32_t mid = (loi + hii) / 2;
        const bool ok = lo_inc ? (val(mid) >= lo) : (val(mid) > lo);
        if (ok) hii = mid; else loi = mid + 1;
      }
      a = loi;
    }
    {
      uint32_t loi = a, hii = cnt;
      while (loi < hii) {
        uint32_t mid = (loi + hii) / 2;
        const bool ok = hi_inc ? (val(mid) <= hi) : (val(mid) < hi);
        if (ok) loi = mid + 1; else hii = mid;
      }
      b = loi;
    }
    if (a >= b) return;
    std::string perm_buf;
    const char* perm = src->Read(perm_off + a * 2, (b - a) * 2, perm_buf);
    if (!src->ok()) return;
    std::vector<uint16_t> ords;
    ords.reserve(b - a);
    for (uint32_t i = 0; i < b - a; ++i) ords.push_back(GetU16(perm + i * 2));
    std::sort(ords.begin(), ords.end());
    std::vector<uint32_t> all;
    all.reserve(cnt);
    while (pc.Valid()) {
      all.push_back(pc.Row());
      pc.Next();
    }
    rows_.reserve(ords.size());
    for (uint16_t o : ords) rows_.push_back(all[o]);  // ords asc, all asc
  }

  bool Valid() const override { return pos_ < rows_.size(); }
  uint32_t Row() const override { return rows_[pos_]; }
  void Next() override { ++pos_; }
  void AdvanceTo(uint32_t t) override {
    pos_ = static_cast<uint32_t>(
        std::lower_bound(rows_.begin() + pos_, rows_.end(), t) - rows_.begin());
  }

 private:
  std::vector<uint32_t> rows_;
  uint32_t pos_ = 0;
};

// K-way min-heap merge over leaf cursors. RowIds are unique across leaves.
class MergedCursorOnDemand : public RowCursor {
 public:
  explicit MergedCursorOnDemand(
      std::vector<std::unique_ptr<BlockCursorOnDemand>> blocks)
      : blocks_(std::move(blocks)) {
    for (auto& b : blocks_)
      if (b->Valid()) heap_.push(b.get());
  }
  bool Valid() const override { return !heap_.empty(); }
  uint32_t Row() const override { return heap_.top()->Row(); }
  void Next() override {
    BlockCursorOnDemand* top = heap_.top();
    heap_.pop();
    top->Next();
    if (top->Valid()) heap_.push(top);
  }
  void AdvanceTo(uint32_t t) override {
    while (!heap_.empty() && heap_.top()->Row() < t) {
      BlockCursorOnDemand* top = heap_.top();
      heap_.pop();
      top->AdvanceTo(t);
      if (top->Valid()) heap_.push(top);
    }
  }

 private:
  struct Cmp {
    bool operator()(const BlockCursorOnDemand* a,
                    const BlockCursorOnDemand* b) const {
      return a->Row() > b->Row();
    }
  };
  std::vector<std::unique_ptr<BlockCursorOnDemand>> blocks_;
  std::priority_queue<BlockCursorOnDemand*, std::vector<BlockCursorOnDemand*>, Cmp>
      heap_;
};
}  // namespace

std::unique_ptr<RowCursor> ContReaderOnDemand::OpenCursor(double lo, bool lo_inc,
                                                          double hi,
                                                          bool hi_inc) {
  const BlockRange br = Overlap(lo, lo_inc, hi, hi_inc);
  if (!br.any) return nullptr;
  std::vector<std::unique_ptr<BlockCursorOnDemand>> blocks;
  std::string sbuf;
  // A leaf is interior when its [min, max] fits the query range. Leaves are
  // value-sorted and disjoint. Only the two end leaves can be boundary.
  auto leaf_interior = [&](const char* srec) {
    const double mn = GetF64(srec), mx = GetF64(srec + 8);
    const bool lo_ok = lo_inc ? (mn >= lo) : (mn > lo);
    const bool hi_ok = hi_inc ? (mx <= hi) : (mx < hi);
    return lo_ok && hi_ok;
  };
  // Page-granular mode. Announce every leaf's range up front so the source
  // batches the reads. Interior leaves name their postings only.
  if (AsyncPageBatch()) {
    std::vector<BlobRange> want;
    want.reserve(br.last_block - br.first_block + 1);
    for (uint32_t b = br.first_block; b <= br.last_block; ++b) {
      const char* srec = SummaryRec(b, sbuf);
      if (!src_->ok()) return nullptr;
      const uint32_t begin_rel =
          leaf_interior(srec) ? GetU32(srec + 28) : GetU32(srec + 20);
      uint64_t end_rel;
      if (b + 1 < n_blocks_) {
        end_rel = static_cast<uint64_t>(ValuesOff(b + 1)) +
                  kMaxPostingBlockBytes;
        if (!src_->ok()) return nullptr;
      } else {
        // Last leaf: header, skip table and one worst-case block per block.
        const uint32_t cnt = GetU32(srec + 16);
        const uint32_t nbk =
            (cnt + kPostingsBlockSize - 1) / kPostingsBlockSize;
        end_rel = static_cast<uint64_t>(GetU32(srec + 28)) + 8 +
                  static_cast<uint64_t>(nbk) * (8 + kMaxPostingBlockBytes);
      }
      if (end_rel <= begin_rel ||
          end_rel - begin_rel > std::numeric_limits<uint32_t>::max()) {
        continue;  // corrupt directory, skip the hint
      }
      const uint32_t off = region_off_ + begin_rel;
      want.push_back(
          {off, src_->Clamp(off, static_cast<uint32_t>(end_rel - begin_rel))});
    }
    if (!want.empty()) src_->PrefetchRanges(want.data(), want.size());
  }
  // The interior leaves form one contiguous run [fi, li_end). Pin their
  // postings as one extent shared by every interior cursor.
  std::unique_ptr<WindowBlobSource> range_win;
  if (LocalExtentCap() != 0) {
    uint32_t fi = br.first_block;
    uint32_t li_end = br.last_block + 1;  // exclusive
    {
      const char* fs = SummaryRec(fi, sbuf);
      if (!src_->ok()) return nullptr;
      if (!leaf_interior(fs)) ++fi;
    }
    if (fi < li_end) {
      const char* ls = SummaryRec(li_end - 1, sbuf);
      if (!src_->ok()) return nullptr;
      if (!leaf_interior(ls)) --li_end;
    }
    if (fi < li_end) {
      const char* fs = SummaryRec(fi, sbuf);
      if (!src_->ok()) return nullptr;
      const uint32_t span_begin_rel = GetU32(fs + 28);
      const uint32_t last = li_end - 1;
      uint64_t span_end_rel;
      if (last + 1 < n_blocks_) {
        span_end_rel = static_cast<uint64_t>(ValuesOff(last + 1)) +
                       kMaxPostingBlockBytes;
      } else {
        const char* ls = SummaryRec(last, sbuf);
        if (!src_->ok()) return nullptr;
        const uint32_t cnt = GetU32(ls + 16);
        const uint32_t nbk =
            (cnt + kPostingsBlockSize - 1) / kPostingsBlockSize;
        span_end_rel = static_cast<uint64_t>(GetU32(ls + 28)) + 8 +
                       static_cast<uint64_t>(nbk) *
                           (8 + kMaxPostingBlockBytes);
      }
      if (!src_->ok()) return nullptr;
      if (span_end_rel > span_begin_rel &&
          span_end_rel - span_begin_rel <=
              std::numeric_limits<uint32_t>::max()) {
        const uint32_t span_len = src_->Clamp(
            region_off_ + span_begin_rel,
            static_cast<uint32_t>(span_end_rel - span_begin_rel));
        range_win = std::make_unique<WindowBlobSource>(
            src_, region_off_ + span_begin_rel, span_len);
        if (!range_win->ok()) return nullptr;  // FailIfError sees it on src_
      }
    }
  }
  for (uint32_t b = br.first_block; b <= br.last_block; ++b) {
    const char* srec = SummaryRec(b, sbuf);
    if (!src_->ok()) return nullptr;
    const bool interior = leaf_interior(srec);
    // Bound the leaf's postings extent from the directory so the cursor can
    // fetch it before reading the header.
    uint32_t plen = 0;
    if (LocalExtentCap() != 0) {  // cap 0, the bound would go unused
      const uint32_t postings_rel = GetU32(srec + 28);
      uint64_t pend;
      if (b + 1 < n_blocks_) {
        pend = ValuesOff(b + 1);
        if (!src_->ok()) return nullptr;
      } else {
        const uint32_t cnt = GetU32(srec + 16);
        const uint32_t nbk =
            (cnt + kPostingsBlockSize - 1) / kPostingsBlockSize;
        pend = static_cast<uint64_t>(postings_rel) + 8 +
               static_cast<uint64_t>(nbk) * (8 + kMaxPostingBlockBytes);
      }
      if (pend > postings_rel &&
          pend - postings_rel <= std::numeric_limits<uint32_t>::max()) {
        plen = static_cast<uint32_t>(pend - postings_rel);
      }
    }
    // An interior leaf reads its postings from the shared extent. A boundary
    // leaf gets its own window over its record.
    std::unique_ptr<WindowBlobSource> win;
    BlobSource* rd = src_;
    if (interior && range_win != nullptr) {
      rd = range_win.get();
    } else if (!interior && LocalExtentCap() != 0) {
      const uint32_t span_begin = region_off_ + GetU32(srec + 20);
      uint64_t span_end;
      if (b + 1 < n_blocks_) {
        span_end = static_cast<uint64_t>(region_off_) + ValuesOff(b + 1) +
                   kMaxPostingBlockBytes;
      } else {
        const uint32_t cnt = GetU32(srec + 16);
        const uint32_t nb =
            (cnt + kPostingsBlockSize - 1) / kPostingsBlockSize;
        span_end = static_cast<uint64_t>(region_off_) + GetU32(srec + 28) + 8 +
                   static_cast<uint64_t>(nb) * (8 + kMaxPostingBlockBytes);
      }
      if (!src_->ok()) return nullptr;
      if (span_end > span_begin &&
          span_end - span_begin <= std::numeric_limits<uint32_t>::max()) {
        const uint32_t span_len = src_->Clamp(
            span_begin, static_cast<uint32_t>(span_end - span_begin));
        win = std::make_unique<WindowBlobSource>(src_, span_begin, span_len);
        if (!win->ok()) return nullptr;  // FailIfError sees it on src_
        rd = win.get();
      }
    }
    blocks.push_back(std::make_unique<BlockCursorOnDemand>(
        rd, region_off_, srec, lo, lo_inc, hi, hi_inc, !interior, plen));
  }
  return std::make_unique<MergedCursorOnDemand>(std::move(blocks));
}

uint64_t OnDemandEstimate(BlobSource& src,
                          const std::vector<uint32_t>& region_off,
                          const SAIFact& f) {
  const uint32_t region = region_off[f.attr_idx];
  if (f.is_cat) {
    TrieEntry e;
    const uint32_t trie_off = region + src.U32(region);
    if (!TrieLookupOnDemand(src, trie_off, f.cat_value, e)) return 0;
    return e.count;
  }
  return ContReaderOnDemand(&src, region).Estimate(f.lo, f.lo_inc, f.hi,
                                                   f.hi_inc);
}

std::unique_ptr<RowCursor> OnDemandOpenCursor(
    BlobSource* src, const std::vector<uint32_t>& region_off,
    const SAIFact& f) {
  const uint32_t region = region_off[f.attr_idx];
  if (f.is_cat) {
    TrieEntry e;
    const uint32_t trie_off = region + src->U32(region);
    if (!TrieLookupOnDemand(*src, trie_off, f.cat_value, e)) return nullptr;
    return std::make_unique<PostingsCursorOnDemand>(src, region + e.postings_off);
  }
  return ContReaderOnDemand(src, region)
      .OpenCursor(f.lo, f.lo_inc, f.hi, f.hi_inc);
}

}  // namespace experiment::sai
