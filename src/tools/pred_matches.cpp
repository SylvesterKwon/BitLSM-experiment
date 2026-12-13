// Per-query, per-predicate match counts of a read workload: for each read
// query, how many rows each of its predicates matches on its own. A property
// of the query and the data, independent of the access method. Counted from a
// si-ck DB, whose composite-key index holds one (attr, value, PK) key per row
// and attribute, so a predicate's count is the length of its key range.
// Offline and read-only. query_id numbers reads in workload order, joining
// honk_player's read CSV. Counts are listed in filter_attrs order.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <cxxopts.hpp>
#include <rocksdb/db.h>
#include <rocksdb/filter_policy.h>
#include <rocksdb/slice_transform.h>
#include <rocksdb/table.h>

#include "bit_lsm.h"
#include "json_record_parser.h"
#include "rocksdb_common_option.h"
#include "si_benchmark_common.h"
#include "taxi_schema.h"
#include "tsv_parser.h"

using namespace rocksdb;

namespace {

// Key layout of SICKBinding's secondary CF.
constexpr uint32_t kIdxNoPrefixSize = 4;
constexpr uint32_t kSiPrefixLength = 16;
constexpr uint32_t kPrefixSize = kIdxNoPrefixSize + kSiPrefixLength;

uint64_t CountPoint(DB* db, ColumnFamilyHandle* si_cf,
                    const benchmark::SILookup& lookup) {
  ReadOptions ro;
  ro.total_order_seek = true;
  uint64_t n = 0;
  for (const auto& val : lookup.sk_values) {
    std::string sk = val;
    sk.resize(kSiPrefixLength, ' ');
    const std::string prefix = GetInternalSIKey(lookup.attr_idx, sk);
    std::unique_ptr<Iterator> it(db->NewIterator(ro, si_cf));
    for (it->Seek(prefix); it->Valid() && it->key().starts_with(prefix);
         it->Next())
      ++n;
    if (!it->status().ok()) {
      std::cerr << "index scan failed: " << it->status().ToString() << "\n";
      exit(1);
    }
  }
  return n;
}

uint64_t CountRange(DB* db, ColumnFamilyHandle* si_cf,
                    const benchmark::SILookup& lookup) {
  ReadOptions ro;
  ro.total_order_seek = true;

  std::string sk_part(kSiPrefixLength, '\0');
  if (lookup.lower_bound.has_value()) {
    char encoded[8];
    EncodeDoubleOrderPreserving(*lookup.lower_bound, encoded);
    sk_part.assign(encoded, 8);
    sk_part.resize(kSiPrefixLength, '\0');
  }
  const std::string seek_key = GetInternalSIKey(lookup.attr_idx, sk_part);
  std::string attr_prefix = std::to_string(lookup.attr_idx);
  attr_prefix.resize(kIdxNoPrefixSize, ' ');

  uint64_t n = 0;
  std::unique_ptr<Iterator> it(db->NewIterator(ro, si_cf));
  for (it->Seek(seek_key); it->Valid(); it->Next()) {
    const Slice key = it->key();
    if (key.size() < kPrefixSize || !key.starts_with(attr_prefix)) break;
    const double v = DecodeDoubleOrderPreserving(key.data() + kIdxNoPrefixSize);
    if (lookup.lower_bound.has_value() &&
        (lookup.lower_inclusive ? v < *lookup.lower_bound
                                : v <= *lookup.lower_bound))
      continue;
    if (lookup.upper_bound.has_value() &&
        (lookup.upper_inclusive ? v > *lookup.upper_bound
                                : v >= *lookup.upper_bound))
      break;
    ++n;
  }
  if (!it->status().ok()) {
    std::cerr << "index scan failed: " << it->status().ToString() << "\n";
    exit(1);
  }
  return n;
}

// Identifies a lookup across queries, so a repeated predicate is counted once.
std::string LookupMemoKey(const benchmark::SILookup& lookup) {
  std::ostringstream os;
  os.precision(17);
  os << lookup.attr_idx << '|';
  if (lookup.type == benchmark::SILookupType::kPointLookup) {
    os << 'p';
    for (const auto& v : lookup.sk_values) os << v.size() << ':' << v;
  } else {
    os << 'r';
    if (lookup.lower_bound)
      os << (lookup.lower_inclusive ? '[' : '(') << *lookup.lower_bound;
    os << ',';
    if (lookup.upper_bound)
      os << *lookup.upper_bound << (lookup.upper_inclusive ? ']' : ')');
  }
  return os.str();
}

}  // namespace

int main(int argc, char* argv[]) {
  cxxopts::Options opts("pred_matches",
                        "Per-predicate match counts of a read workload");
  // clang-format off
  opts.add_options()
    ("db_path", "si-ck DB", cxxopts::value<std::string>())
    ("workload", "Read workload TSV", cxxopts::value<std::string>())
    ("indexed_attrs", "Comma-separated taxi attrs, as used when building",
     cxxopts::value<std::string>())
    ("output", "CSV path", cxxopts::value<std::string>())
    ("query_limit", "Stop after N queries (0 = all)",
     cxxopts::value<uint64_t>()->default_value("0"));
  // clang-format on
  auto result = opts.parse(argc, argv);
  if (!result.count("db_path") || !result.count("workload") ||
      !result.count("indexed_attrs") || !result.count("output")) {
    std::cerr << "Required: --db_path, --workload, --indexed_attrs, --output\n";
    return 1;
  }
  const uint64_t query_limit = result["query_limit"].as<uint64_t>();

  // Attribute remapping to the indexed attr space. ParseFilters must yield
  // honk_player's attr indices.
  auto all_columns = honk::GetTaxiColumns();
  auto col_map = honk::BuildColumnIndexMap();
  std::vector<uint32_t> indexed;
  std::istringstream iss(result["indexed_attrs"].as<std::string>());
  for (std::string tok; std::getline(iss, tok, ',');) {
    auto it = col_map.find(tok);
    if (it == col_map.end()) {
      std::cerr << "Unknown attribute: " << tok << "\n";
      return 1;
    }
    indexed.push_back(it->second);
  }
  col_map.clear();
  std::vector<honk::TaxiColumn> remapped;
  for (uint32_t i = 0; i < indexed.size(); ++i) {
    col_map[all_columns[indexed[i]].name] = i;
    remapped.push_back(all_columns[indexed[i]]);
  }
  const bit_lsm::BitLSMOptions bitlsm_opts =
      honk::BuildTaxiBitLSMOptions(indexed);

  // Same column families and secondary-CF options as SICKBinding::Open.
  Options db_opts;
  experiment::ApplyRocksdbCommonOptions(db_opts);
  BlockBasedTableOptions primary_table;
  experiment::ApplyRocksdbCommonTableOptions(primary_table);
  experiment::ApplyRecordCfBloom(primary_table);
  ColumnFamilyOptions primary_cf(db_opts);
  primary_cf.table_factory.reset(NewBlockBasedTableFactory(primary_table));
  BlockBasedTableOptions si_table;
  experiment::ApplyRocksdbCommonTableOptions(si_table);
  si_table.filter_policy.reset(NewBloomFilterPolicy(10, false));
  si_table.whole_key_filtering = false;
  ColumnFamilyOptions si_cf_opts(db_opts);
  si_cf_opts.prefix_extractor.reset(NewCappedPrefixTransform(kPrefixSize));
  si_cf_opts.table_factory.reset(NewBlockBasedTableFactory(si_table));

  DB* db = nullptr;
  std::vector<ColumnFamilyHandle*> handles;
  Status s = DB::OpenForReadOnly(
      db_opts, result["db_path"].as<std::string>(),
      {{kDefaultColumnFamilyName, primary_cf}, {"standalone_index", si_cf_opts}},
      &handles, &db);
  if (!s.ok()) {
    std::cerr << "Failed to open DB: " << s.ToString() << "\n";
    return 1;
  }
  ColumnFamilyHandle* si_cf = handles[1];

  std::ofstream out(result["output"].as<std::string>());
  out << "query_id,query_attr_num,filter_attrs,pred_matches\n";

  std::map<std::string, uint64_t> counted;
  honk::TSVReader reader(result["workload"].as<std::string>());
  honk::Operation op;
  uint64_t query_id = 0;
  while (reader.Next(op) && (query_limit == 0 || query_id < query_limit)) {
    if (op.type != honk::OpType::READ) continue;
    auto parsed = honk::ParseFilters(std::get<honk::ReadOp>(op.data).json,
                                     remapped, col_map);
    auto plan = benchmark::MapQueryToSILookups(parsed.query, bitlsm_opts);
    if (!plan.post_filter_query.clause_groups.empty()) {
      std::cerr << "query " << query_id
                << " has a predicate the index cannot count\n";
      return 1;
    }
    out << query_id << "," << parsed.k << ",\"" << parsed.attr_names << "\",\"";
    for (size_t i = 0; i < plan.si_lookups.size(); ++i) {
      const auto& lookup = plan.si_lookups[i];
      auto [it, inserted] = counted.try_emplace(LookupMemoKey(lookup), 0);
      if (inserted)
        it->second = lookup.type == benchmark::SILookupType::kPointLookup
                         ? CountPoint(db, si_cf, lookup)
                         : CountRange(db, si_cf, lookup);
      out << (i ? ";" : "") << it->second;
    }
    out << "\"\n";
    out.flush();
    ++query_id;
    if (query_id % 50 == 0)
      std::cout << "[pred_matches] " << query_id << " queries\n" << std::flush;
  }

  for (auto* h : handles) db->DestroyColumnFamilyHandle(h);
  delete db;
  std::cout << "[pred_matches] wrote " << query_id << " queries\n";
  return 0;
}
