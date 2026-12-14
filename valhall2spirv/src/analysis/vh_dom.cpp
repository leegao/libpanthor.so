#include "analysis/vh_dom.h"

#include <algorithm>
#include <queue>
#include <unordered_map>

namespace v2s {

namespace {

/**
 * Iterative DFS computing post-order over an arbitrary adjacency list,
 * returning Reverse Post-Order (RPO).
 */
std::vector<uint32_t> compute_rpo(uint32_t root,
                                  uint32_t node_count,
                                  const std::vector<std::vector<uint32_t>> &adj) {
    std::vector<uint8_t> visited(node_count, 0u);
    std::vector<uint32_t> post;
    post.reserve(node_count);

    struct Frame {
        uint32_t node;
        size_t next_edge;
    };
    std::vector<Frame> stack;
    stack.reserve(64u);

    visited[root] = 1u;
    stack.push_back({root, 0u});

    while (!stack.empty()) {
        Frame &f = stack.back();
        const auto &edges = adj[f.node];
        if (f.next_edge < edges.size()) {
            const uint32_t nxt = edges[f.next_edge++];
            if (!visited[nxt]) {
                visited[nxt] = 1u;
                stack.push_back({nxt, 0u});
            }
        } else {
            post.push_back(f.node);
            stack.pop_back();
        }
    }

    std::reverse(post.begin(), post.end());
    return post;
}

/**
 * Cooper-Harvey-Kennedy (2001) iterative immediate-dominator algorithm.
 */
std::vector<int32_t> compute_chk_idom(uint32_t root,
                                      uint32_t node_count,
                                      const std::vector<uint32_t> &rpo,
                                      const std::vector<int32_t> &rpo_idx,
                                      const std::vector<std::vector<uint32_t>> &preds) {
    std::vector<int32_t> idom(node_count, -1);
    idom[root] = static_cast<int32_t>(root);

    auto intersect = [&](int32_t b1, int32_t b2) noexcept -> int32_t {
        int32_t f1 = b1;
        int32_t f2 = b2;
        while (f1 != f2) {
            while (rpo_idx[f1] > rpo_idx[f2]) {
                f1 = idom[f1];
            }
            while (rpo_idx[f2] > rpo_idx[f1]) {
                f2 = idom[f2];
            }
        }
        return f1;
    };

    bool changed = true;
    while (changed) {
        changed = false;
        for (uint32_t b : rpo) {
            if (b == root) continue;
            int32_t new_idom = -1;
            for (uint32_t p : preds[b]) {
                if (idom[p] == -1) continue;
                if (new_idom == -1) {
                    new_idom = static_cast<int32_t>(p);
                } else {
                    new_idom = intersect(static_cast<int32_t>(p), new_idom);
                }
            }
            if (new_idom != -1 && idom[b] != new_idom) {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    return idom;
}

void compute_tree_timestamps(uint32_t root,
                             uint32_t node_count,
                             const std::vector<std::vector<uint32_t>> &children,
                             std::vector<uint32_t> &tin,
                             std::vector<uint32_t> &tout) {
    tin.assign(node_count, 0u);
    tout.assign(node_count, 0u);

    struct Frame {
        uint32_t node;
        size_t next_child;
    };
    std::vector<Frame> stack;
    stack.reserve(64u);
    uint32_t timer = 1u;

    tin[root] = timer++;
    stack.push_back({root, 0u});

    while (!stack.empty()) {
        Frame &f = stack.back();
        const auto &ch = children[f.node];
        if (f.next_child < ch.size()) {
            const uint32_t c = ch[f.next_child++];
            tin[c] = timer++;
            stack.push_back({c, 0u});
        } else {
            tout[f.node] = timer++;
            stack.pop_back();
        }
    }
}

}  // namespace

bool VhDomInfo::in_loop(uint32_t b, uint32_t loop_idx) const noexcept {
    if (loop_idx >= loops.size()) return false;
    const auto &body = loops[loop_idx].body;
    return std::binary_search(body.begin(), body.end(), b);
}

void vh_compute_dom_info(const VhCfg &cfg, VhDomInfo &out) {
    const uint32_t saved_synth = out.synthetic_latches_inserted;
    out = VhDomInfo{};
    out.synthetic_latches_inserted = saved_synth;

    const uint32_t n = static_cast<uint32_t>(cfg.blocks.size());
    out.num_blocks = n;
    out.virtual_exit = n;
    if (n == 0u) return;

    // 1. Forward Dominator Tree (Cooper-Harvey-Kennedy)
    std::vector<std::vector<uint32_t>> fwd_adj(n);
    std::vector<std::vector<uint32_t>> fwd_preds(n);
    for (uint32_t b = 0u; b < n; ++b) {
        const auto &bb = cfg.blocks[b];
        for (uint8_t s = 0u; s < bb.num_succs; ++s) {
            fwd_adj[b].push_back(bb.succ[s]);
            fwd_preds[bb.succ[s]].push_back(b);
        }
    }

    out.rpo_order = compute_rpo(0u, n, fwd_adj);
    out.rpo_index.assign(n, -1);
    for (size_t i = 0u; i < out.rpo_order.size(); ++i) {
        out.rpo_index[out.rpo_order[i]] = static_cast<int32_t>(i);
    }

    out.idom = compute_chk_idom(0u, n, out.rpo_order, out.rpo_index, fwd_preds);
    out.dom_children.assign(n, {});
    for (uint32_t b = 1u; b < n; ++b) {
        if (out.idom[b] >= 0) {
            out.dom_children[static_cast<uint32_t>(out.idom[b])].push_back(b);
        }
    }
    compute_tree_timestamps(0u, n, out.dom_children, out.dom_tin, out.dom_tout);

    // 2. Post-Dominator Tree (Cooper-Harvey-Kennedy on reversed graph + virtual_exit)
    const uint32_t pn = n + 1u;
    const uint32_t vexit = n;
    std::vector<std::vector<uint32_t>> rev_adj(pn);
    std::vector<std::vector<uint32_t>> rev_preds(pn);

    for (uint32_t b = 0u; b < n; ++b) {
        const auto &bb = cfg.blocks[b];
        if (bb.num_succs == 0u) {
            rev_adj[vexit].push_back(b);
            rev_preds[b].push_back(vexit);
        } else {
            for (uint8_t s = 0u; s < bb.num_succs; ++s) {
                rev_adj[bb.succ[s]].push_back(b);
                rev_preds[b].push_back(bb.succ[s]);
            }
        }
    }

    std::vector<uint32_t> rev_rpo = compute_rpo(vexit, pn, rev_adj);
    if (rev_rpo.size() < pn) {
        // Connect any exitless/infinite-loop blocks to virtual_exit so post-dominance is total.
        std::vector<uint8_t> seen(pn, 0u);
        for (uint32_t x : rev_rpo) seen[x] = 1u;
        for (uint32_t b = 0u; b < n; ++b) {
            if (!seen[b]) {
                rev_adj[vexit].push_back(b);
                rev_preds[b].push_back(vexit);
            }
        }
        rev_rpo = compute_rpo(vexit, pn, rev_adj);
    }

    std::vector<int32_t> rev_rpo_idx(pn, -1);
    for (size_t i = 0u; i < rev_rpo.size(); ++i) {
        rev_rpo_idx[rev_rpo[i]] = static_cast<int32_t>(i);
    }

    out.ipdom = compute_chk_idom(vexit, pn, rev_rpo, rev_rpo_idx, rev_preds);
    out.pdom_children.assign(pn, {});
    for (uint32_t b = 0u; b < n; ++b) {
        if (out.ipdom[b] >= 0) {
            out.pdom_children[static_cast<uint32_t>(out.ipdom[b])].push_back(b);
        }
    }
    compute_tree_timestamps(vexit, pn, out.pdom_children, out.pdom_tin, out.pdom_tout);

    // 3. Natural Loop Detection (back-edges u -> h where h dom u)
    std::unordered_map<uint32_t, std::vector<uint32_t>> header_latches;
    for (uint32_t u = 0u; u < n; ++u) {
        const auto &bb = cfg.blocks[u];
        for (uint8_t s = 0u; s < bb.num_succs; ++s) {
            const uint32_t h = bb.succ[s];
            if (out.dominates(h, u)) {
                header_latches[h].push_back(u);
            }
        }
    }

    std::vector<uint32_t> headers;
    headers.reserve(header_latches.size());
    for (const auto &kv : header_latches) headers.push_back(kv.first);
    std::sort(headers.begin(), headers.end());

    for (uint32_t h : headers) {
        VhNaturalLoop loop{};
        loop.header = h;
        loop.latches = header_latches[h];
        std::sort(loop.latches.begin(), loop.latches.end());
        loop.latches.erase(std::unique(loop.latches.begin(), loop.latches.end()), loop.latches.end());

        std::vector<uint8_t> in_body(n, 0u);
        std::vector<uint32_t> wl;
        in_body[h] = 1u;
        for (uint32_t latch : loop.latches) {
            if (!in_body[latch]) {
                in_body[latch] = 1u;
                wl.push_back(latch);
            }
        }
        while (!wl.empty()) {
            const uint32_t cur = wl.back();
            wl.pop_back();
            for (uint32_t p : fwd_preds[cur]) {
                if (!in_body[p]) {
                    in_body[p] = 1u;
                    wl.push_back(p);
                }
            }
        }

        for (uint32_t b = 0u; b < n; ++b) {
            if (in_body[b]) loop.body.push_back(b);
        }
        for (uint32_t b : loop.body) {
            const auto &bb = cfg.blocks[b];
            for (uint8_t s = 0u; s < bb.num_succs; ++s) {
                const uint32_t tgt = bb.succ[s];
                if (!in_body[tgt]) {
                    loop.exits.push_back(tgt);
                }
            }
        }
        std::sort(loop.exits.begin(), loop.exits.end());
        loop.exits.erase(std::unique(loop.exits.begin(), loop.exits.end()), loop.exits.end());
        out.loops.push_back(std::move(loop));
    }

    // Order loops outermost-first so parent/depth and innermost block_loop are deterministic.
    std::sort(out.loops.begin(), out.loops.end(), [](const VhNaturalLoop &a, const VhNaturalLoop &b) {
        if (a.body.size() != b.body.size()) return a.body.size() > b.body.size();
        return a.header < b.header;
    });

    out.block_loop.assign(n, -1);
    for (uint32_t i = 0u; i < out.loops.size(); ++i) {
        const uint32_t h = out.loops[i].header;
        if (out.block_loop[h] != -1) {
            out.loops[i].parent_loop = static_cast<uint32_t>(out.block_loop[h]);
            out.loops[i].depth = out.loops[out.loops[i].parent_loop].depth + 1u;
        } else {
            out.loops[i].parent_loop = UINT32_MAX;
            out.loops[i].depth = 1u;
        }
        for (uint32_t b : out.loops[i].body) {
            out.block_loop[b] = static_cast<int32_t>(i);
        }
    }

    // 4. Irreducibility check (Hecht-Ullman theorem):
    // A CFG is reducible iff removing all dominating back-edges yields a DAG.
    std::vector<uint32_t> indeg(n, 0u);
    std::vector<std::vector<uint32_t>> dag_adj(n);
    for (uint32_t u = 0u; u < n; ++u) {
        const auto &bb = cfg.blocks[u];
        for (uint8_t s = 0u; s < bb.num_succs; ++s) {
            const uint32_t v = bb.succ[s];
            if (out.dominates(v, u)) continue;  // Dominating back-edge
            dag_adj[u].push_back(v);
            ++indeg[v];
        }
    }

    std::queue<uint32_t> q;
    for (uint32_t b = 0u; b < n; ++b) {
        if (indeg[b] == 0u) q.push(b);
    }
    uint32_t visited_dag = 0u;
    while (!q.empty()) {
        const uint32_t u = q.front();
        q.pop();
        ++visited_dag;
        for (uint32_t v : dag_adj[u]) {
            if (--indeg[v] == 0u) q.push(v);
        }
    }
    out.is_irreducible = (visited_dag < n);
}

uint32_t vh_insert_synthetic_latches(VhCfg &cfg, VhDomInfo &dom) {
    uint32_t inserted = 0u;
    for (const auto &loop : dom.loops) {
        if (loop.latches.size() <= 1u) continue;
        if (cfg.blocks.size() >= kVhMaxBasicBlocks) break;

        const uint32_t h = loop.header;
        const uint32_t latch_id = static_cast<uint32_t>(cfg.blocks.size());

        VhBasicBlock syn{};
        syn.id = latch_id;
        syn.start_pc = cfg.blocks[h].start_pc;
        syn.end_pc = cfg.blocks[h].start_pc;  // Empty synthetic block
        syn.term_kind = VhTermKind::UncondBranch;
        syn.succ[0] = h;
        syn.num_succs = 1u;
        syn.is_synthetic = true;
        cfg.blocks.push_back(std::move(syn));

        for (uint32_t u : loop.latches) {
            auto &ub = cfg.blocks[u];
            for (uint8_t s = 0u; s < ub.num_succs; ++s) {
                if (ub.succ[s] == h) {
                    ub.succ[s] = latch_id;
                }
            }
        }
        ++inserted;
    }

    if (inserted > 0u) {
        // Rebuild predecessor lists and recompute dominance cleanly.
        for (auto &bb : cfg.blocks) bb.preds.clear();
        for (uint32_t b = 0u; b < cfg.blocks.size(); ++b) {
            const auto &bb = cfg.blocks[b];
            for (uint8_t s = 0u; s < bb.num_succs; ++s) {
                auto &preds = cfg.blocks[bb.succ[s]].preds;
                if (std::find(preds.begin(), preds.end(), b) == preds.end()) {
                    preds.push_back(b);
                }
            }
        }
        dom.synthetic_latches_inserted += inserted;
        vh_compute_dom_info(cfg, dom);
    }
    return inserted;
}

}  // namespace v2s
