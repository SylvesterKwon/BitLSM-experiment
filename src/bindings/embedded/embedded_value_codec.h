#pragma once
// Row codec and predicate evaluation for the Per-Block Filters baseline. Rows
// use bit_lsm's shared format, ValueLayout, EncodeValue and DecodeAttr. Every
// method writes identical rows and differs only in indexing. The predicate
// below is the baseline's own.
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "bit_lsm_option.h"  // bit_lsm::BitLSMOptions, IndexType
#include "bit_lsm_query.h"   // bit_lsm::BitLSMQuery, QueryCondition, CompareOp
#include "bit_lsm_utils.h"   // ValueLayout, EncodeValue, DecodeAttr

namespace experiment::embedded {

class EmbeddedCodec {
 public:
  // The layout is built from the schema once and passed in. Building one
  // allocates four vectors.
  static void Encode(const bit_lsm::ValueLayout& layout,
                     const std::vector<Attr>& attrs, std::string_view payload,
                     std::string& out) {
    bit_lsm::EncodeValue(layout, attrs, payload, out);
  }

  static bit_lsm::AttrView DecodeAttr(const bit_lsm::ValueLayout& layout,
                                      std::string_view value,
                                      uint32_t attr_idx) {
    return bit_lsm::DecodeAttr(layout, value, attr_idx);
  }

  static bool Evaluate(const bit_lsm::BitLSMQuery& q, std::string_view value,
                       const bit_lsm::ValueLayout& layout) {
    for (const auto& clause : q.clause_groups) {
      bool clause_ok = false;  // OR within clause
      for (const auto& c : clause) {
        if (EvalOne(c, value, layout)) { clause_ok = true; break; }
      }
      if (!clause_ok) return false;  // AND across clauses
    }
    return true;
  }

 private:
  static bool EvalOne(const bit_lsm::QueryCondition& c, std::string_view value,
                      const bit_lsm::ValueLayout& layout) {
    auto a = DecodeAttr(layout, value, c.attr_idx);
    // A NULL attribute matches no comparison.
    if (std::holds_alternative<std::monostate>(a)) return false;
    if (layout.specs[c.attr_idx].index_type == bit_lsm::IndexType::kEquality) {
      return c.op == bit_lsm::CompareOp::EQUAL &&
             std::get<std::string_view>(a) == std::get<std::string>(c.value);
    }
    double x = std::get<double>(a);
    double v = std::get<double>(c.value);
    switch (c.op) {
      case bit_lsm::CompareOp::EQUAL:         return x == v;
      case bit_lsm::CompareOp::LESS_EQUAL:    return x <= v;
      case bit_lsm::CompareOp::GREATER_EQUAL: return x >= v;
      case bit_lsm::CompareOp::LESS:          return x < v;
      case bit_lsm::CompareOp::GREATER:       return x > v;
    }
    return false;
  }
};

}  // namespace experiment::embedded
