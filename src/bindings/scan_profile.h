#pragma once
// Per-query CPU breakdown of a scan, built on BitLSM's thread-local
// PerfContext. Off unless SetScanProfileEnabled(true). A binding brackets the
// span its wall clock covers with BeginScanProfile()/EndScanProfile(), and the
// driver collects the result with TakeScanProfile().
#include <cstdint>
#include <ctime>

#include "bit_lsm_perf_context.h"

namespace experiment {

// Phases of the baselines' read paths that have no counterpart in BitLSM's.
enum ScanPhase : uint8_t {
  // Embedded Postings: the per-query ranking pass over every SST's index.
  kPhaseIndexRank = bit_lsm::kPerfFirstUserPhase,
  // Lazy Bitmaps: the fold of one bitmap key's fragments in the merge
  // operator.
  kPhaseFragmentMerge,
  // Lazy Bitmaps: rowid -> PK translation.
  kPhaseLocate,
};

struct ScanProfile {
  bool valid = false;
  // Phases and counters of the scan thread over the span.
  bit_lsm::PerfContext perf;
  // CPU time of the whole process over the same span.
  uint64_t process_cpu_ns = 0;
};

inline bool g_scan_profile_enabled = false;
inline thread_local ScanProfile tl_scan_profile;
inline thread_local uint64_t tl_process_cpu_start_ns = 0;

inline void SetScanProfileEnabled(bool on) { g_scan_profile_enabled = on; }

inline uint64_t ProcessCpuNanos() {
  timespec ts;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
         static_cast<uint64_t>(ts.tv_nsec);
}

inline void BeginScanProfile() {
  if (!g_scan_profile_enabled) return;
  tl_scan_profile.valid = false;
  tl_process_cpu_start_ns = ProcessCpuNanos();
  bit_lsm::GetPerfContext()->Start();
}

inline void EndScanProfile() {
  bit_lsm::PerfContext* perf = bit_lsm::GetPerfContext();
  if (!perf->enabled) return;
  perf->Stop();
  tl_scan_profile.process_cpu_ns = ProcessCpuNanos() - tl_process_cpu_start_ns;
  tl_scan_profile.perf = *perf;
  tl_scan_profile.valid = true;
}

// The profile of the last bracketed scan on this thread. Invalid when
// profiling is off or the scan took a path that is not bracketed.
inline ScanProfile TakeScanProfile() {
  ScanProfile out = tl_scan_profile;
  tl_scan_profile.valid = false;
  return out;
}

}  // namespace experiment
