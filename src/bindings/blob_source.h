#pragma once
// Byte-range access to one SSTable's user-defined-index (UDI) blob, shared by
// the on-demand readers (SAI, Embedded). A resident reader keeps the blob in
// the block cache. FileBlobSource reads ranges from the SST file and caches
// them page by page in the same block cache as the data blocks, so the index
// competes for the same cache. The builder writes the UDI block uncompressed.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "rocksdb/advanced_cache.h"  // Cache::Handle cannot be forward-declared

namespace rocksdb {
class BlockBasedTable;
struct FSReadRequest;
}

namespace experiment {

// Page size for blob reads, the same 4 KB as the data blocks. Pages are keyed
// by file offset, 4 KB aligned.
inline constexpr uint32_t kBlobPageSize = 4096;

// Process-wide totals for the on-demand path. These reads bypass
// BlockBasedTable and RocksDB's tickers. One binding per process.
struct BlobSourceStats {
  uint64_t page_hits = 0;    // pages served from the block cache
  uint64_t page_misses = 0;  // pages read from the SST file
  uint64_t bytes_read = 0;   // bytes read from the SST file, in full pages
  uint64_t span_reads = 0;   // span-path preads, one per run of missing pages
  uint64_t extent_hits = 0;    // extents served from the block cache
  uint64_t extent_misses = 0;  // extents read from the SST file, one pread each
  // preads by the single-page path. page_misses counts pages.
  uint64_t single_page_reads = 0;
  uint64_t batch_calls = 0;  // MultiRead calls issued by PrefetchRanges
  uint64_t batch_reads = 0;  // device reads in those calls, one per missing run
};
BlobSourceStats GetBlobSourceStats();
void ResetBlobSourceStats();

// One contiguous blob range as a single block-cache entry. Raw bytes, decoded
// per query.
struct CachedExtent {
  std::unique_ptr<char[]> bytes;
  size_t len = 0;
};

// RAII pin over one fetched extent. Holds the cache handle while a cursor
// decodes, or owns the buffer when there is no cache entry. Move-only.
// data() == nullptr means nothing was fetched.
class PinnedExtent {
 public:
  PinnedExtent() = default;
  PinnedExtent(rocksdb::Cache* cache, rocksdb::Cache::Handle* handle,
               const char* data, size_t len)
      : cache_(cache), handle_(handle), data_(data), len_(len) {}
  explicit PinnedExtent(std::unique_ptr<CachedExtent> owned)
      : owned_(std::move(owned)),
        data_(owned_->bytes.get()),
        len_(owned_->len) {}
  PinnedExtent(PinnedExtent&& o) noexcept { *this = std::move(o); }
  PinnedExtent& operator=(PinnedExtent&& o) noexcept {
    Release();
    cache_ = o.cache_;
    handle_ = o.handle_;
    owned_ = std::move(o.owned_);
    data_ = o.data_;
    len_ = o.len_;
    o.cache_ = nullptr;
    o.handle_ = nullptr;
    o.data_ = nullptr;
    o.len_ = 0;
    return *this;
  }
  PinnedExtent(const PinnedExtent&) = delete;
  PinnedExtent& operator=(const PinnedExtent&) = delete;
  ~PinnedExtent() { Release(); }
  void Release() {
    if (cache_ != nullptr && handle_ != nullptr) cache_->Release(handle_);
    cache_ = nullptr;
    handle_ = nullptr;
    owned_.reset();
    data_ = nullptr;
    len_ = 0;
  }
  const char* data() const { return data_; }
  size_t size() const { return len_; }

 private:
  rocksdb::Cache* cache_ = nullptr;
  rocksdb::Cache::Handle* handle_ = nullptr;
  std::unique_ptr<CachedExtent> owned_;
  const char* data_ = nullptr;
  size_t len_ = 0;
};

// One blob range to prefetch. Offsets are blob-relative.
struct BlobRange {
  uint32_t rel_off;
  uint32_t len;
};

class BlobSource {
 public:
  virtual ~BlobSource() = default;

  // Copies [rel_off, rel_off + len) into `scratch` and returns it. Always a
  // copy. A cached page may be evicted once its handle is released.
  virtual const char* Read(uint32_t rel_off, uint32_t len,
                           std::string& scratch) = 0;
  virtual uint64_t BlobSize() const = 0;

  // Fetches [rel_off, rel_off + len) as one pinned extent. The base reads
  // through Read() into a pin-owned buffer. FileBlobSource caches the extent.
  // Empty pin if LocalExtentCap() is 0 or the read failed.
  virtual PinnedExtent FetchExtent(uint32_t rel_off, uint32_t len);

  // Prefetch hint. Called before the first Read() with every range the reader
  // will touch. Bytes still come through Read()/FetchExtent(). A failed or
  // skipped prefetch is not an error. Ranges need not be sorted or disjoint.
  virtual void PrefetchRanges(const BlobRange* /*ranges*/, size_t /*n*/) {}

  // False after a failed read. The query path stops on it. Virtual so
  // WindowBlobSource can include the source it delegates to.
  virtual bool ok() const { return ok_; }

  uint16_t U16(uint32_t rel_off) {
    uint16_t v;
    std::memcpy(&v, Read(rel_off, 2, scratch_), 2);
    return v;
  }
  uint32_t U32(uint32_t rel_off) {
    uint32_t v;
    std::memcpy(&v, Read(rel_off, 4, scratch_), 4);
    return v;
  }
  double F64(uint32_t rel_off) {
    double v;
    std::memcpy(&v, Read(rel_off, 8, scratch_), 8);
    return v;
  }

  // Bytes available from rel_off to the end of the blob, capped at `want`.
  uint32_t Clamp(uint32_t rel_off, uint32_t want) const {
    const uint64_t left = BlobSize() - rel_off;
    return static_cast<uint32_t>(std::min<uint64_t>(want, left));
  }

 protected:
  bool ok_ = true;

 private:
  std::string scratch_;
};

// Reads through the SST file, caching pages in the table's block cache. Built
// from the table passed to UserDefinedIndexReader::SetTable. The table's Rep
// supplies the file, the blob handle and the cache-key base. Page keys are
// base_cache_key.WithOffset(file_offset >> 2). The table outlives the reader.
// A source is per query.
class FileBlobSource : public BlobSource {
 public:
  explicit FileBlobSource(const rocksdb::BlockBasedTable* table);

  const char* Read(uint32_t rel_off, uint32_t len,
                   std::string& scratch) override;
  uint64_t BlobSize() const override { return blob_size_; }

  // Extents are block-cache entries (HIGH priority, role kIndexBlock). A miss
  // is one pread of the extent. An over-cap extent or a refused insert gets a
  // pin-owned buffer.
  PinnedExtent FetchExtent(uint32_t rel_off, uint32_t len) override;

  // Uncached pages covering `ranges` are grouped into runs of consecutive
  // pages and submitted in one RandomAccessFileReader::MultiRead. Results are
  // cached as ordinary page entries. A failed request is left uncached.
  void PrefetchRanges(const BlobRange* ranges, size_t n) override;

 private:
  // [file_begin, file_end) run of consecutive missing pages.
  using PageRun = std::pair<uint64_t, uint64_t>;
  void SubmitBatch(std::vector<PageRun>& runs);
  // Under EXP_SAI_ASYNC_VERIFY, re-reads one completed request synchronously
  // and aborts on a mismatch.
  void VerifyRequest(const rocksdb::FSReadRequest& req);
  // Caches one completed run as page entries, each counted as a page miss.
  void CacheRunPages(uint64_t run_begin, uint64_t run_end, const char* bytes);

  // Copies [in_page, in_page + n) of one page into `dst`. `data_begin` is the
  // page key, clamped to the blob. `page_len` is the page's intersection with
  // the blob.
  bool ReadFromPage(uint64_t data_begin, uint32_t page_len, uint32_t in_page,
                    uint32_t n, char* dst);

  // Multi-page reads. Cached pages are copied out. Each run of consecutive
  // missing pages is one ReadStretch pread.
  const char* ReadSpan(uint32_t rel_off, uint32_t len, std::string& scratch);
  // One pread of [data_begin, data_end), a run of missing pages. Copies the
  // part inside [abs_begin, abs_end) into `out` and caches each page.
  bool ReadStretch(uint64_t data_begin, uint64_t data_end, uint64_t abs_begin,
                   uint64_t abs_end, char* out);

  const rocksdb::BlockBasedTable* table_;
  uint64_t blob_offset_ = 0;  // file offset of the blob (rep->udi_handle)
  uint64_t blob_size_ = 0;
};

// Serves a blob already in memory. For tests.
class MemBlobSource : public BlobSource {
 public:
  MemBlobSource(const char* base, uint64_t size) : base_(base), size_(size) {}
  const char* Read(uint32_t rel_off, uint32_t len, std::string& scratch) override {
    if (static_cast<uint64_t>(rel_off) + len > size_) {
      ok_ = false;
      scratch.assign(len, '\0');
      return scratch.data();
    }
    scratch.assign(base_ + rel_off, len);
    return scratch.data();
  }
  uint64_t BlobSize() const override { return size_; }

 private:
  const char* base_;
  uint64_t size_;
};

// Cap on extents that may enter the cache. An over-cap extent is still fetched
// in one read but bypasses the cache. The pin owns the buffer.
inline constexpr uint64_t kMaxLocalExtentBytes = 64ull << 20;

// Active cap. kMaxLocalExtentBytes, or EXP_SAI_LOCAL_EXTENT_MB read once at
// first use. 0 disables extent fetching. FetchExtent then returns empty pins
// and the cursors fall back to Read(). The setter is for tests.
uint64_t LocalExtentCap();
void SetLocalExtentCapForTest(uint64_t cap);

// Batched submission of on-demand index reads. On when EXP_SAI_ASYNC_INDEX is
// set and not 0, read once at first use. Off, PrefetchRanges returns at once.
// The setter is for tests.
bool AsyncIndexReads();
void SetAsyncIndexReadsForTest(bool on);

// Whether readers should announce their ranges up front. Only the page path
// batches. Under extent fetching a page prefetch would read the same bytes
// twice.
inline bool AsyncPageBatch() {
  return AsyncIndexReads() && LocalExtentCap() == 0;
}

// Pins one window of the blob through `under`'s FetchExtent and serves reads
// inside it from the pinned bytes. Reads outside the window, or every read
// when the fetch failed, fall through to `under`.
class WindowBlobSource : public BlobSource {
 public:
  WindowBlobSource(BlobSource* under, uint32_t win_off, uint32_t win_len)
      : under_(under), win_off_(win_off) {
    win_ = under_->FetchExtent(win_off, win_len);
    fetched_ = win_.data() != nullptr;
  }
  const char* Read(uint32_t rel_off, uint32_t len,
                   std::string& scratch) override {
    if (fetched_ && rel_off >= win_off_ &&
        static_cast<uint64_t>(rel_off) + len <= win_off_ + win_.size()) {
      scratch.assign(win_.data() + (rel_off - win_off_), len);
      return scratch.data();
    }
    return under_->Read(rel_off, len, scratch);
  }
  uint64_t BlobSize() const override { return under_->BlobSize(); }
  bool ok() const override { return ok_ && under_->ok(); }

 private:
  BlobSource* under_;
  uint32_t win_off_;
  PinnedExtent win_;  // pinned for the window's lifetime
  bool fetched_ = false;
};

}  // namespace experiment
