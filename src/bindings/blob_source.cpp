#include "blob_source.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "cache/cache_key.h"
#include "file/random_access_file_reader.h"
#include "rocksdb/advanced_cache.h"
#include "table/block_based/block_based_table_reader.h"

namespace experiment {
using namespace rocksdb;

namespace {

std::atomic<uint64_t> g_page_hits{0};
std::atomic<uint64_t> g_page_misses{0};
std::atomic<uint64_t> g_bytes_read{0};
std::atomic<uint64_t> g_span_reads{0};
std::atomic<uint64_t> g_extent_hits{0};
std::atomic<uint64_t> g_extent_misses{0};
std::atomic<uint64_t> g_single_page_reads{0};
std::atomic<uint64_t> g_batch_calls{0};
std::atomic<uint64_t> g_batch_reads{0};

// Requests per MultiRead. The batch is the queue depth. The cap bounds the
// scratch buffer RocksDB allocates per call.
constexpr size_t kMaxBatchRequests = 128;

// A read touching at least this many pages takes the span path.
constexpr uint32_t kMinSpanPages = 2;

// One cached blob page. The cache owns the buffer.
struct BlobPage {
  std::unique_ptr<char[]> data;
  size_t size = 0;
};

void DeleteBlobPage(Cache::ObjectPtr obj, MemoryAllocator* /*allocator*/) {
  delete static_cast<BlobPage*>(obj);
}

// Charged to the cache as an index block.
const Cache::CacheItemHelper* BlobPageHelper() {
  static const Cache::CacheItemHelper helper(CacheEntryRole::kIndexBlock,
                                             &DeleteBlobPage);
  return &helper;
}

void DeleteCachedExtent(Cache::ObjectPtr obj, MemoryAllocator* /*allocator*/) {
  delete static_cast<CachedExtent*>(obj);
}

// Charged to the cache as an index block.
const Cache::CacheItemHelper* CachedExtentHelper() {
  static const Cache::CacheItemHelper helper(CacheEntryRole::kIndexBlock,
                                             &DeleteCachedExtent);
  return &helper;
}

// EXP_SAI_LOCAL_EXTENT_MB, else kMaxLocalExtentBytes. Read once.
std::atomic<uint64_t>& LocalExtentCapVar() {
  static std::atomic<uint64_t> cap{[] {
    if (const char* mb = std::getenv("EXP_SAI_LOCAL_EXTENT_MB")) {
      return static_cast<uint64_t>(std::atoll(mb)) << 20;
    }
    return kMaxLocalExtentBytes;
  }()};
  return cap;
}

// EXP_SAI_ASYNC_INDEX, else off. Read once.
std::atomic<bool>& AsyncIndexReadsVar() {
  static std::atomic<bool> on{[] {
    const char* e = std::getenv("EXP_SAI_ASYNC_INDEX");
    return e != nullptr && e[0] != '0';
  }()};
  return on;
}

// EXP_SAI_ASYNC_VERIFY re-reads each batched request synchronously and
// compares. Off by default. Doubles index I/O.
bool AsyncVerify() {
  static const bool on = [] {
    const char* e = std::getenv("EXP_SAI_ASYNC_VERIFY");
    return e != nullptr && e[0] != '0';
  }();
  return on;
}

}  // namespace

bool AsyncIndexReads() {
  return AsyncIndexReadsVar().load(std::memory_order_relaxed);
}
void SetAsyncIndexReadsForTest(bool on) {
  AsyncIndexReadsVar().store(on, std::memory_order_relaxed);
}

uint64_t LocalExtentCap() {
  return LocalExtentCapVar().load(std::memory_order_relaxed);
}
void SetLocalExtentCapForTest(uint64_t cap) {
  LocalExtentCapVar().store(cap, std::memory_order_relaxed);
}

BlobSourceStats GetBlobSourceStats() {
  return {g_page_hits.load(std::memory_order_relaxed),
          g_page_misses.load(std::memory_order_relaxed),
          g_bytes_read.load(std::memory_order_relaxed),
          g_span_reads.load(std::memory_order_relaxed),
          g_extent_hits.load(std::memory_order_relaxed),
          g_extent_misses.load(std::memory_order_relaxed),
          g_single_page_reads.load(std::memory_order_relaxed),
          g_batch_calls.load(std::memory_order_relaxed),
          g_batch_reads.load(std::memory_order_relaxed)};
}

void ResetBlobSourceStats() {
  g_page_hits.store(0, std::memory_order_relaxed);
  g_page_misses.store(0, std::memory_order_relaxed);
  g_bytes_read.store(0, std::memory_order_relaxed);
  g_span_reads.store(0, std::memory_order_relaxed);
  g_extent_hits.store(0, std::memory_order_relaxed);
  g_extent_misses.store(0, std::memory_order_relaxed);
  g_single_page_reads.store(0, std::memory_order_relaxed);
  g_batch_calls.store(0, std::memory_order_relaxed);
  g_batch_reads.store(0, std::memory_order_relaxed);
}

PinnedExtent BlobSource::FetchExtent(uint32_t rel_off, uint32_t len) {
  if (len == 0 || LocalExtentCap() == 0) return {};
  auto extent = std::make_unique<CachedExtent>();
  extent->bytes = std::make_unique<char[]>(len);
  extent->len = len;
  std::string scratch;
  const char* p = Read(rel_off, len, scratch);
  if (!ok()) return {};
  std::memcpy(extent->bytes.get(), p, len);
  return PinnedExtent(std::move(extent));
}

FileBlobSource::FileBlobSource(const BlockBasedTable* table)
    : table_(table),
      blob_offset_(table->get_rep()->udi_handle.offset()),
      blob_size_(table->get_rep()->udi_handle.size()) {}

bool FileBlobSource::ReadFromPage(uint64_t data_begin, uint32_t page_len,
                                  uint32_t in_page, uint32_t n, char* dst) {
  const auto* rep = table_->get_rep();
  // Null under no_block_cache=true. Reads are then uncached.
  Cache* cache = rep->table_options.block_cache.get();
  // Keyed by data_begin. The first page's aligned boundary lies before the
  // blob and could collide with a data block's key.
  const CacheKey key = rep->base_cache_key.WithOffset(data_begin >> 2);

  if (cache != nullptr) {
    if (Cache::Handle* h = cache->BasicLookup(key.AsSlice(), /*stats=*/nullptr)) {
      auto* page = static_cast<BlobPage*>(cache->Value(h));
      assert(page->size == page_len);
      std::memcpy(dst, page->data.get() + in_page, n);
      cache->Release(h);
      g_page_hits.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
  }

  auto page = std::make_unique<BlobPage>();
  page->data = std::make_unique<char[]>(page_len);
  page->size = page_len;
  Slice result;
  // One device-page read. Read realigns offset and length under direct I/O.
  IOStatus s = rep->file->Read(IOOptions(), data_begin, page_len, &result,
                               page->data.get(), /*aligned_buf=*/nullptr);
  if (!s.ok() || result.size() < page_len) {
    ok_ = false;
    return false;
  }
  // Direct I/O may return its own buffer. Copy from result.data().
  if (result.data() != page->data.get()) {
    std::memcpy(page->data.get(), result.data(), result.size());
  }
  std::memcpy(dst, page->data.get() + in_page, n);

  g_page_misses.fetch_add(1, std::memory_order_relaxed);
  g_bytes_read.fetch_add(page_len, std::memory_order_relaxed);
  // Reached only from Read()'s single-page loop.
  g_single_page_reads.fetch_add(1, std::memory_order_relaxed);

  if (cache != nullptr) {
    // No handle is kept. The bytes are already copied out. A refused insert
    // costs a re-read.
    BlobPage* raw = page.release();
    Status is = cache->Insert(key.AsSlice(), raw, BlobPageHelper(),
                              sizeof(BlobPage) + raw->size,
                              /*handle=*/nullptr, Cache::Priority::HIGH);
    if (!is.ok()) delete raw;
  }
  return true;
}

const char* FileBlobSource::Read(uint32_t rel_off, uint32_t len,
                                 std::string& scratch) {
  scratch.resize(len);
  if (len == 0) return scratch.data();
  if (static_cast<uint64_t>(rel_off) + len > blob_size_) {
    ok_ = false;
    return scratch.data();
  }
  {
    // Multi-page reads take the span path, one pread per run of missing pages.
    const uint64_t abs = blob_offset_ + rel_off;
    const uint64_t first_page = abs & ~static_cast<uint64_t>(kBlobPageSize - 1);
    const uint64_t last_page =
        (abs + len - 1) & ~static_cast<uint64_t>(kBlobPageSize - 1);
    if (last_page - first_page >=
        static_cast<uint64_t>(kMinSpanPages - 1) * kBlobPageSize) {
      return ReadSpan(rel_off, len, scratch);
    }
  }
  const uint64_t blob_end = blob_offset_ + blob_size_;
  uint32_t done = 0;
  while (done < len) {
    const uint64_t abs = blob_offset_ + rel_off + done;  // file offset
    // Page grid is 4 KB aligned on file offset. Bytes outside the blob are not
    // cached.
    const uint64_t page_off = abs & ~static_cast<uint64_t>(kBlobPageSize - 1);
    const uint64_t data_begin = std::max(page_off, blob_offset_);
    const uint64_t data_end = std::min(page_off + kBlobPageSize, blob_end);
    const uint32_t page_len = static_cast<uint32_t>(data_end - data_begin);
    const uint32_t in_page = static_cast<uint32_t>(abs - data_begin);
    const uint32_t n = std::min(len - done, page_len - in_page);
    if (!ReadFromPage(data_begin, page_len, in_page, n,
                      scratch.data() + done)) {
      return scratch.data();
    }
    done += n;
  }
  return scratch.data();
}

const char* FileBlobSource::ReadSpan(uint32_t rel_off, uint32_t len,
                                     std::string& scratch) {
  const auto* rep = table_->get_rep();
  Cache* cache = rep->table_options.block_cache.get();
  const uint64_t blob_end = blob_offset_ + blob_size_;
  const uint64_t abs_begin = blob_offset_ + rel_off;
  const uint64_t abs_end = abs_begin + len;

  // Cached pages are copied out. Each run of missing pages is one pread.
  bool in_stretch = false;
  uint64_t stretch_begin = 0, stretch_end = 0;
  for (uint64_t page_off =
           abs_begin & ~static_cast<uint64_t>(kBlobPageSize - 1);
       page_off < abs_end; page_off += kBlobPageSize) {
    const uint64_t data_begin = std::max(page_off, blob_offset_);
    const uint64_t data_end = std::min(page_off + kBlobPageSize, blob_end);
    bool hit = false;
    if (cache != nullptr) {
      const CacheKey key = rep->base_cache_key.WithOffset(data_begin >> 2);
      if (Cache::Handle* h =
              cache->BasicLookup(key.AsSlice(), /*stats=*/nullptr)) {
        auto* page = static_cast<BlobPage*>(cache->Value(h));
        assert(page->size == data_end - data_begin);
        const uint64_t cb = std::max(data_begin, abs_begin);
        const uint64_t ce = std::min(data_end, abs_end);
        std::memcpy(scratch.data() + (cb - abs_begin),
                    page->data.get() + (cb - data_begin), ce - cb);
        cache->Release(h);
        g_page_hits.fetch_add(1, std::memory_order_relaxed);
        hit = true;
      }
    }
    if (hit) {
      if (in_stretch) {
        in_stretch = false;
        if (!ReadStretch(stretch_begin, stretch_end, abs_begin, abs_end,
                         scratch.data())) {
          return scratch.data();
        }
      }
    } else {
      if (!in_stretch) {
        in_stretch = true;
        stretch_begin = data_begin;
      }
      stretch_end = data_end;
    }
  }
  if (in_stretch) {
    ReadStretch(stretch_begin, stretch_end, abs_begin, abs_end,
                scratch.data());
  }
  return scratch.data();
}

bool FileBlobSource::ReadStretch(uint64_t data_begin, uint64_t data_end,
                                 uint64_t abs_begin, uint64_t abs_end,
                                 char* out) {
  const auto* rep = table_->get_rep();
  Cache* cache = rep->table_options.block_cache.get();
  const size_t n = static_cast<size_t>(data_end - data_begin);
  auto buf = std::make_unique<char[]>(n);
  Slice result;
  // A stretch may start or end mid-page. Read realigns under direct I/O.
  IOStatus s = rep->file->Read(IOOptions(), data_begin, n, &result, buf.get(),
                               /*aligned_buf=*/nullptr);
  if (!s.ok() || result.size() < n) {
    ok_ = false;
    return false;
  }
  // Direct I/O may return its own buffer. Read from result.data().
  const char* bytes = result.data();
  g_span_reads.fetch_add(1, std::memory_order_relaxed);
  g_bytes_read.fetch_add(n, std::memory_order_relaxed);

  // Cache the stretch as data_begin-keyed pages. A refused insert is skipped.
  const uint64_t blob_end = blob_offset_ + blob_size_;
  for (uint64_t page_off =
           data_begin & ~static_cast<uint64_t>(kBlobPageSize - 1);
       page_off < data_end; page_off += kBlobPageSize) {
    const uint64_t pb = std::max(page_off, blob_offset_);
    const uint64_t pe = std::min(page_off + kBlobPageSize, blob_end);
    const uint32_t page_len = static_cast<uint32_t>(pe - pb);
    const char* page_bytes = bytes + (pb - data_begin);
    const uint64_t cb = std::max(pb, abs_begin);
    const uint64_t ce = std::min(pe, abs_end);
    if (cb < ce) {
      std::memcpy(out + (cb - abs_begin), page_bytes + (cb - pb), ce - cb);
    }
    g_page_misses.fetch_add(1, std::memory_order_relaxed);
    if (cache != nullptr) {
      auto page = std::make_unique<BlobPage>();
      page->data = std::make_unique<char[]>(page_len);
      page->size = page_len;
      std::memcpy(page->data.get(), page_bytes, page_len);
      const CacheKey key = rep->base_cache_key.WithOffset(pb >> 2);
      BlobPage* raw = page.release();
      Status is = cache->Insert(key.AsSlice(), raw, BlobPageHelper(),
                                sizeof(BlobPage) + raw->size,
                                /*handle=*/nullptr, Cache::Priority::HIGH);
      if (!is.ok()) delete raw;
    }
  }
  return true;
}

void FileBlobSource::PrefetchRanges(const BlobRange* ranges, size_t n) {
  if (ranges == nullptr || n == 0 || !AsyncIndexReads()) return;
  const auto* rep = table_->get_rep();
  Cache* cache = rep->table_options.block_cache.get();
  const uint64_t blob_end = blob_offset_ + blob_size_;

  // 1. Expand the ranges onto the 4 KB page grid, sort, dedup.
  std::vector<uint64_t> pages;
  for (size_t i = 0; i < n; ++i) {
    const uint32_t rel = ranges[i].rel_off, len = ranges[i].len;
    if (len == 0 || static_cast<uint64_t>(rel) + len > blob_size_) continue;
    const uint64_t abs_begin = blob_offset_ + rel;
    const uint64_t abs_end = abs_begin + len;
    for (uint64_t p = abs_begin & ~static_cast<uint64_t>(kBlobPageSize - 1);
         p < abs_end; p += kBlobPageSize) {
      pages.push_back(p);
    }
  }
  if (pages.empty()) return;
  std::sort(pages.begin(), pages.end());
  pages.erase(std::unique(pages.begin(), pages.end()), pages.end());

  // 2. Skip cached pages. The lookup is not counted as a hit.
  std::vector<PageRun> runs;
  PageRun cur{0, 0};
  bool in_run = false;
  for (uint64_t page_off : pages) {
    // Page key, clamped to the blob.
    const uint64_t data_begin = std::max(page_off, blob_offset_);
    const uint64_t data_end = std::min(page_off + kBlobPageSize, blob_end);
    bool cached = false;
    if (cache != nullptr) {
      const CacheKey key = rep->base_cache_key.WithOffset(data_begin >> 2);
      if (Cache::Handle* h =
              cache->BasicLookup(key.AsSlice(), /*stats=*/nullptr)) {
        cache->Release(h);
        cached = true;
      }
    }
    if (cached) {
      in_run = false;
      continue;
    }
    // Consecutive missing pages become one request. A cached page breaks the
    // run.
    if (in_run && cur.second == data_begin) {
      cur.second = data_end;
    } else {
      if (in_run) runs.push_back(cur);
      cur = {data_begin, data_end};
      in_run = true;
    }
    if (runs.size() >= kMaxBatchRequests) SubmitBatch(runs);
  }
  if (in_run) runs.push_back(cur);
  SubmitBatch(runs);
}

void FileBlobSource::SubmitBatch(std::vector<PageRun>& runs) {
  if (runs.empty()) return;
  const auto* rep = table_->get_rep();
  size_t total = 0;
  for (const PageRun& r : runs) {
    total += static_cast<size_t>(r.second - r.first);
  }
  // One scratch block for the batch. Under direct I/O the results point into
  // MultiRead's own aligned buffer.
  std::unique_ptr<char[]> scratch(new char[total]);
  std::vector<FSReadRequest> reqs(runs.size());
  size_t at = 0;
  for (size_t i = 0; i < runs.size(); ++i) {
    reqs[i].offset = runs[i].first;
    reqs[i].len = static_cast<size_t>(runs[i].second - runs[i].first);
    reqs[i].scratch = scratch.get() + at;
    at += reqs[i].len;
  }
  // MultiRead requires increasing, non-overlapping offsets. The runs come from
  // a sorted, deduplicated page list.
  AlignedBuf aligned;
  IOStatus s = rep->file->MultiRead(IOOptions(), reqs.data(), reqs.size(),
                                    &aligned);
  g_batch_calls.fetch_add(1, std::memory_order_relaxed);
  g_batch_reads.fetch_add(reqs.size(), std::memory_order_relaxed);
  if (s.ok()) {
    for (size_t i = 0; i < reqs.size(); ++i) {
      // A short or failed sub-request is left uncached. ok_ is not set. A
      // failed prefetch must not abort a query.
      if (!reqs[i].status.ok() || reqs[i].result.size() < reqs[i].len) continue;
      g_bytes_read.fetch_add(reqs[i].len, std::memory_order_relaxed);
      if (AsyncVerify()) VerifyRequest(reqs[i]);
      CacheRunPages(reqs[i].offset, reqs[i].offset + reqs[i].len,
                    reqs[i].result.data());
    }
  }
  runs.clear();
}

void FileBlobSource::VerifyRequest(const rocksdb::FSReadRequest& req) {
  const auto* rep = table_->get_rep();
  std::unique_ptr<char[]> buf(new char[req.len]);
  Slice got;
  IOStatus s = rep->file->Read(IOOptions(), req.offset, req.len, &got,
                               buf.get(), /*aligned_buf=*/nullptr);
  if (!s.ok() || got.size() != req.len ||
      std::memcmp(got.data(), req.result.data(), req.len) != 0) {
    std::fprintf(stderr,
                 "[blob_source] BATCH MISMATCH at offset %llu len %zu\n",
                 static_cast<unsigned long long>(req.offset), req.len);
    std::abort();
  }
}

void FileBlobSource::CacheRunPages(uint64_t run_begin, uint64_t run_end,
                                   const char* bytes) {
  const auto* rep = table_->get_rep();
  Cache* cache = rep->table_options.block_cache.get();
  const uint64_t blob_end = blob_offset_ + blob_size_;
  // Must match ReadStretch: same chunking, keys, charge and priority.
  for (uint64_t page_off =
           run_begin & ~static_cast<uint64_t>(kBlobPageSize - 1);
       page_off < run_end; page_off += kBlobPageSize) {
    const uint64_t pb = std::max(page_off, blob_offset_);
    const uint64_t pe = std::min(page_off + kBlobPageSize, blob_end);
    if (pb >= pe) continue;
    const uint32_t page_len = static_cast<uint32_t>(pe - pb);
    g_page_misses.fetch_add(1, std::memory_order_relaxed);
    if (cache == nullptr) continue;
    auto page = std::make_unique<BlobPage>();
    page->data = std::make_unique<char[]>(page_len);
    page->size = page_len;
    std::memcpy(page->data.get(), bytes + (pb - run_begin), page_len);
    const CacheKey key = rep->base_cache_key.WithOffset(pb >> 2);
    BlobPage* raw = page.release();
    Status is = cache->Insert(key.AsSlice(), raw, BlobPageHelper(),
                              sizeof(BlobPage) + raw->size,
                              /*handle=*/nullptr, Cache::Priority::HIGH);
    if (!is.ok()) delete raw;
  }
}

PinnedExtent FileBlobSource::FetchExtent(uint32_t rel_off, uint32_t len) {
  const uint64_t cap = LocalExtentCap();
  if (len == 0 || cap == 0) return {};  // cap 0 disables extent fetching
  if (static_cast<uint64_t>(rel_off) + len > blob_size_) {
    ok_ = false;
    return {};
  }
  const auto* rep = table_->get_rep();
  Cache* cache = rep->table_options.block_cache.get();
  const uint64_t abs = blob_offset_ + rel_off;  // file offset of the extent
  // Bit 63 tags extent keys so they cannot collide with page keys. Distinct
  // extents start at least 4 bytes apart.
  const CacheKey key =
      rep->base_cache_key.WithOffset((abs >> 2) | (1ULL << 63));
  // Over-cap extents bypass the cache. Also capped at capacity/16, so a
  // multi-MB extent cannot wipe a small default cache.
  const bool cacheable =
      cache != nullptr &&
      len <= std::min<uint64_t>(cap, cache->GetCapacity() / 16);

  if (cacheable) {
    if (Cache::Handle* h =
            cache->BasicLookup(key.AsSlice(), /*stats=*/nullptr)) {
      auto* extent = static_cast<CachedExtent*>(cache->Value(h));
      // Extents sharing a start can differ in length. A longer cached extent
      // serves a shorter request. A shorter one is replaced below.
      if (extent->len >= len) {
        g_extent_hits.fetch_add(1, std::memory_order_relaxed);
        return PinnedExtent(cache, h, extent->bytes.get(), extent->len);
      }
      cache->Release(h);
    }
  }

  // Miss. One pread of the extent into the entry's buffer. No page entries
  // are created.
  auto extent = std::make_unique<CachedExtent>();
  extent->bytes = std::make_unique<char[]>(len);
  extent->len = len;
  Slice result;
  IOStatus s = rep->file->Read(IOOptions(), abs, len, &result,
                               extent->bytes.get(), /*aligned_buf=*/nullptr);
  if (!s.ok() || result.size() < len) {
    ok_ = false;
    return {};
  }
  // Direct I/O may return its own buffer. Copy from result.data().
  if (result.data() != extent->bytes.get()) {
    std::memcpy(extent->bytes.get(), result.data(), len);
  }
  g_extent_misses.fetch_add(1, std::memory_order_relaxed);
  g_bytes_read.fetch_add(len, std::memory_order_relaxed);

  if (cacheable) {
    // Insert with a handle so the entry stays pinned while the caller decodes.
    // A refused insert falls through to the owned pin.
    Cache::Handle* h = nullptr;
    CachedExtent* raw = extent.get();
    Status is = cache->Insert(key.AsSlice(), raw, CachedExtentHelper(),
                              sizeof(CachedExtent) + len, &h,
                              Cache::Priority::HIGH);
    if (is.ok()) {
      extent.release();  // the cache owns it now
      return PinnedExtent(cache, h, raw->bytes.get(), raw->len);
    }
  }
  return PinnedExtent(std::move(extent));
}

}  // namespace experiment
