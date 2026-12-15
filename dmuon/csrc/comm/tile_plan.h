#pragma once
// CPU-side tile planner shared by pool_reduce and pool_bcast.
//
// Segments are cut into 64 KiB (or smaller, when split_small is enabled) tiles,
// interleaved proportionally across segments, distributed round-robin across
// intra-node rails per owner node, and partitioned across per-node pipelines so
// each pipeline has a single chain direction.
#include "owner_layout.h"
#include "scaleout_common.cuh"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <vector>

namespace dmuon_comm {

constexpr size_t kTileBytes = 65536;
constexpr int kTileThreads = 256;
constexpr int kTilePipelinesPerCta = 2;

struct TileTask {
  unsigned long long seg_off;
  unsigned int bytes;  // multiple of 16, <= kTileBytes
  int seg;
  int owner_node, owner_lsa;
  int pad0, pad1;
};
static_assert(sizeof(TileTask) == 32, "TileTask layout");

struct TilePlanConfig {
  int n_cons = 16;
  int dc = 4;
  bool interleave_nodes = false;
  bool split_small = true;
  size_t split_min = 4096;
};

struct TilePlan {
  TilePlanConfig cfg;
  int lsa = 0, nodes = 0, n_tasks = 0, n_streams = 0;
  std::vector<TileTask> tasks;    // stream-major
  std::vector<int> stream_begin;  // n_streams + 1
};

inline TilePlan build_tile_plan(const std::vector<OwnerSegment>& segs, int lsa, int nodes,
                                const TilePlanConfig& cfg) {
  if (segs.empty() || lsa < 1 || nodes < 1) {
    throw std::runtime_error("tile plan: empty table or topology");
  }
  TilePlan p;
  p.cfg = cfg;
  p.lsa = lsa;
  p.nodes = nodes;
  const int pipes = cfg.n_cons * kTilePipelinesPerCta;
  p.n_streams = lsa * pipes;
  std::vector<std::vector<TileTask>> streams(static_cast<size_t>(p.n_streams));
  std::vector<int> rail_ord(static_cast<size_t>(lsa), 0);
  std::vector<TileTask> all;
  std::vector<double> key;

  for (size_t s = 0; s < segs.size(); ++s) {
    const auto& g = segs[s];
    if (g.bytes == 0 || g.bytes % 16 || g.owner_rank < 0 || g.owner_rank >= lsa * nodes) {
      throw std::runtime_error("tile plan: segments must be non-empty, 16B multiples, owners in range");
    }
    size_t tile = kTileBytes;
    if (cfg.split_small) {
      const size_t per_rail = (g.bytes + static_cast<size_t>(lsa) - 1) / static_cast<size_t>(lsa);
      tile = std::min(kTileBytes, std::max<size_t>(cfg.split_min, (per_rail + 4095) / 4096 * 4096));
    }
    for (size_t off = 0; off < g.bytes; off += tile) {
      TileTask t{};
      t.seg_off = off;
      t.bytes = static_cast<unsigned>(std::min(tile, g.bytes - off));
      t.seg = static_cast<int>(s);
      t.owner_node = g.owner_rank / lsa;
      t.owner_lsa = g.owner_rank % lsa;
      all.push_back(t);
      key.push_back((static_cast<double>(off) + 0.5 * t.bytes) / static_cast<double>(g.bytes));
    }
  }

  std::vector<size_t> order(all.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return key[a] < key[b]; });

  std::vector<unsigned long long> node_bytes(static_cast<size_t>(nodes), 0);
  for (const auto& t : all) node_bytes[static_cast<size_t>(t.owner_node)] += t.bytes;
  std::vector<int> pstart(static_cast<size_t>(nodes), 0), pcount(static_cast<size_t>(nodes), 0);
  const bool partition = nodes <= pipes;
  if (partition) {
    unsigned long long total = 0;
    int owners_with_bytes = 0;
    for (auto v : node_bytes) {
      total += v;
      owners_with_bytes += v != 0;
    }
    int left = pipes - owners_with_bytes;
    std::vector<double> rem(static_cast<size_t>(nodes), 0.0);
    for (int o = 0; o < nodes; ++o) {
      if (!node_bytes[static_cast<size_t>(o)]) continue;
      const double want = static_cast<double>(pipes) * node_bytes[static_cast<size_t>(o)] / total - 1.0;
      const int extra = std::max(0, std::min(left, static_cast<int>(want)));
      pcount[static_cast<size_t>(o)] = 1 + extra;
      left -= extra;
      rem[static_cast<size_t>(o)] = want - extra;
    }
    while (left > 0) {
      int best = -1;
      for (int o = 0; o < nodes; ++o) {
        if (node_bytes[static_cast<size_t>(o)] &&
            (best < 0 || rem[static_cast<size_t>(o)] > rem[static_cast<size_t>(best)])) {
          best = o;
        }
      }
      ++pcount[static_cast<size_t>(best)];
      rem[static_cast<size_t>(best)] -= 1.0;
      --left;
    }
    for (int o = 1; o < nodes; ++o) {
      pstart[static_cast<size_t>(o)] = pstart[static_cast<size_t>(o - 1)] + pcount[static_cast<size_t>(o - 1)];
    }
  }

  std::vector<std::vector<int>> pipe_of(static_cast<size_t>(nodes));
  if (partition) {
    if (cfg.interleave_nodes) {
      int next_pipe = 0;
      for (int j = 0; j < pipes && next_pipe < pipes; ++j) {
        for (int o = 0; o < nodes; ++o) {
          if (j < pcount[static_cast<size_t>(o)]) pipe_of[static_cast<size_t>(o)].push_back(next_pipe++);
        }
      }
    } else {
      for (int o = 0; o < nodes; ++o) {
        for (int j = 0; j < pcount[static_cast<size_t>(o)]; ++j) {
          pipe_of[static_cast<size_t>(o)].push_back(pstart[static_cast<size_t>(o)] + j);
        }
      }
    }
  }

  std::vector<long long> node_cnt(static_cast<size_t>(nodes), 0);
  std::vector<long long> rail_node_cnt(static_cast<size_t>(lsa) * nodes, 0);
  for (size_t i = 0; i < order.size(); ++i) {
    const TileTask& t = all[order[i]];
    const size_t o = static_cast<size_t>(t.owner_node);
    const int rail = static_cast<int>(node_cnt[o]++ % lsa);
    const long long k = rail_node_cnt[static_cast<size_t>(rail) * nodes + o]++;
    const int c = partition ? pipe_of[o][static_cast<size_t>(k % pcount[o])] : rail_ord[rail]++ % pipes;
    streams[static_cast<size_t>(rail * pipes + c)].push_back(t);
  }

  p.stream_begin.push_back(0);
  for (const auto& st : streams) {
    p.tasks.insert(p.tasks.end(), st.begin(), st.end());
    p.stream_begin.push_back(static_cast<int>(p.tasks.size()));
  }
  if (p.tasks.size() > static_cast<size_t>(INT_MAX / 2)) {
    throw std::runtime_error("tile plan: too many tiles");
  }
  p.n_tasks = static_cast<int>(p.tasks.size());
  return p;
}

}  // namespace dmuon_comm
