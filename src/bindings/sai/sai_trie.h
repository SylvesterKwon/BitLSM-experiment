#pragma once
// Serialized byte-trie term dictionary for categorical attrs, mirroring
// Cassandra's TrieTermsDictionaryWriter/Reader: byte-comparable trie, leaf
// payload of (postings offset, count), DFS serialization, not page-aware.
// Node: [u8 has_value][if set: u32 postings_off, u32 count][u16 nch]
// [(u8 byte, u32 off) x nch], children sorted by byte.
#include <cstdint>
#include <map>
#include <string>
#include <string_view>

namespace experiment::sai {

struct TrieEntry {
  uint32_t postings_off;
  uint32_t count;
};

class TrieWriter {
 public:
  // Any insertion order. Duplicates assert.
  void Add(std::string_view term, uint32_t postings_off, uint32_t count);
  // Appends [u32 root_off][nodes...] to out. Node offsets are relative to the
  // first appended byte, the region base passed to TrieLookup.
  void AppendTo(std::string& out) const;

 private:
  std::map<std::string, TrieEntry, std::less<>> terms_;
};

// region must point at the first byte TrieWriter appended.
bool TrieLookup(const char* region, std::string_view term, TrieEntry& e);

}  // namespace experiment::sai
