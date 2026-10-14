#pragma once
// Conjunction planning for the SAI baseline. ExtractFacts takes index facts
// from single-condition AND clauses only and tightens repeated range bounds.
// ChooseTopK mirrors Cassandra's KeyRangeIntersectionIterator.Builder: sort
// ascending by estimated count, keep the `limit` most selective. limit <= 0 or
// >= n keeps all. The default limit 2 is cassandra.sai.intersection_clause_limit.
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include "bit_lsm_option.h"
#include "bit_lsm_query.h"

namespace experiment::sai {

struct SAIFact {
  bool is_cat = false;
  uint32_t attr_idx = 0;
  std::string cat_value;
  double lo = -std::numeric_limits<double>::infinity();
  double hi = std::numeric_limits<double>::infinity();
  bool lo_inc = true, hi_inc = true;
  uint64_t est = 0;  // filled by the ranking pass
};

struct SAIPlan {
  std::vector<SAIFact> chosen;  // facts used for index intersection (<= limit)
  bool full_scan = false;       // no usable facts, scan all blocks
};

std::vector<SAIFact> ExtractFacts(const bit_lsm::BitLSMQuery& q,
                                  const bit_lsm::BitLSMOptions& opts);
std::vector<uint32_t> ChooseTopK(const std::vector<SAIFact>& facts, int limit);

}  // namespace experiment::sai
