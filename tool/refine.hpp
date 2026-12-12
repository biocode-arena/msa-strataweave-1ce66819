#pragma once

#include "posterior.hpp"

namespace sw {

inline void split_profile(const Profile& full, const std::vector<uint8_t>& group,
                          Profile& a, Profile& b, std::vector<Step>& old_path,
                          const std::vector<Sequence>& seqs,
                          const std::vector<int>* group_of_row = nullptr) {
    const auto group_id = [&](int id) { return group_of_row ? (*group_of_row)[id] : id; };
    const size_t width = full.columns.size();
    std::vector<uint8_t> used(width);
    for (const auto& row : full.rows) {
        const uint8_t side = group[group_id(row.id)] ? 1 : 2;
        for (size_t i = 0; i < width; ++i) {
            if (row.aligned[i] != '-') used[i] |= side;
        }
    }
    for (const auto& row : full.rows) {
        const bool left = group[group_id(row.id)];
        const uint8_t side = left ? 1 : 2;
        std::string compact;
        compact.reserve(width);
        for (size_t i = 0; i < width; ++i) {
            if (used[i] & side) compact.push_back(row.aligned[i]);
        }
        auto& profile = left ? a : b;
        profile.rows.push_back({row.id, std::move(compact)});
    }
    for (const auto& row : full.anchors) {
        const bool left = group[row.id];
        const uint8_t side = left ? 1 : 2;
        std::string compact;
        compact.reserve(width);
        for (size_t i = 0; i < width; ++i) {
            if (used[i] & side) compact.push_back(row.aligned[i]);
        }
        auto& profile = left ? a : b;
        profile.anchors.push_back({row.id, std::move(compact)});
    }
    compute_columns(a, seqs);
    compute_columns(b, seqs);
    old_path.reserve(width);
    for (uint8_t state : used) {
        if (state) old_path.push_back(state == 3 ? Both : state == 1 ? Left : Right);
    }
}

inline double score_path(const std::vector<Step>& path, const MergeScores& scoring) {
    const auto& a = scoring.a;
    const auto& b = scoring.b;
    const auto& gap = scoring.params.gap;
    const size_t width = b.columns.size();
    const float norm = scoring.norm();
    Step previous = Both;
    size_t i = 0, j = 0;
    double sum = 0.0;
    for (Step step : path) {
        if (step == Both) {
            const float e = norm * scoring.projected.score[i * width + j];
            sum += scoring.cell(i, j, e);
            ++i;
            ++j;
        } else {
            const bool left = step == Left;
            const auto& take = left ? a : b;
            const auto& hold = left ? b : a;
            const size_t pos = left ? j : i;
            const float occ = take.columns[left ? i++ : j++].occupancy;
            const bool terminal = pos == 0 || pos == hold.columns.size();
            const float boundary = hold.boundaries[pos];
            if (step == previous) {
                sum -= occ * gap.extend * (terminal ? gap.terminal : 0.65f + 0.35f * boundary);
            } else {
                sum -= occ * gap.open * (terminal ? gap.terminal : 0.22f + 0.78f * boundary);
            }
        }
        previous = step;
    }
    return sum;
}

inline double alignment_objective(const Profile& profile, const std::vector<Sequence>& seqs,
                                  const Evidence& evidence, const PosteriorScoring& params) {
    const size_t width = profile.columns.size();
    double total = 0.0;
    for (size_t x = 1; x < profile.rows.size(); ++x) {
        const auto& a = profile.rows[x];
        const auto& sa = seqs[a.id];
        for (size_t y = 0; y < x; ++y) {
            const auto& b = profile.rows[y];
            if (!evidence.pair(a.id, b.id).present()) continue;
            const auto& sb = seqs[b.id];
            const auto& pair = evidence.oriented(a.id, b.id);
            size_t i = 0, j = 0;
            double sum = 0;
            Step previous = Both;
            for (size_t c = 0; c < width; ++c) {
                const bool fa = a.aligned[c] != '-', fb = b.aligned[c] != '-';
                if (fa && fb) {
                    sum += params.substitution * blosum[sa.codes[i]][sb.codes[j]] - params.offset;
                    for (size_t k = pair.offset[i]; k < pair.offset[i + 1]; ++k) {
                        const auto e = pair.links[k];
                        if (e.column == static_cast<int>(j)) {
                            sum += e.probability;
                            break;
                        }
                        if (e.column > static_cast<int>(j)) break;
                    }
                    previous = Both;
                } else if (fa) {
                    const float boundary = (j && j < sb.codes.size()) ? 1.0f : params.gap.terminal;
                    sum -= boundary * (previous == Left ? params.gap.extend : params.gap.open);
                    previous = Left;
                } else if (fb) {
                    const float boundary = (i && i < sa.codes.size()) ? 1.0f : params.gap.terminal;
                    sum -= boundary * (previous == Right ? params.gap.extend : params.gap.open);
                    previous = Right;
                }
                i += fa;
                j += fb;
            }
            total += (sa.weight * sb.weight) * sum;
        }
    }
    return total;
}

inline void mark_leaves(const std::vector<GuideNode>& tree, int node, std::vector<uint8_t>& selected) {
    if (tree[node].left < 0) {
        selected[node] = 1;
    } else {
        mark_leaves(tree, tree[node].left, selected);
        mark_leaves(tree, tree[node].right, selected);
    }
}

inline Profile refine(Profile alignment, const std::vector<Sequence>& seqs,
                      const std::vector<GuideNode>& tree, const Evidence& evidence,
                      PosteriorScoring params, int rounds, size_t budget,
                      const std::vector<Sequence>* anchors = nullptr,
                      const std::vector<int>* group_of_row = nullptr, int max_cuts = 0) {
    const int n = anchors ? static_cast<int>(anchors->size()) : static_cast<int>(seqs.size());
    if (n < 3 || rounds <= 0) return alignment;
    const int root = static_cast<int>(tree.size()) - 1;
    std::vector<int> cuts;
    cuts.reserve(root - 1);
    for (int node = root - 1; node >= 0; --node) {
        if (node != tree[root].right) cuts.push_back(node);
    }
    if (max_cuts && static_cast<int>(cuts.size()) > max_cuts) {
        std::stable_sort(cuts.begin(), cuts.end(), [&](int a, int b) {
            return std::min(tree[a].count, n - tree[a].count) >
                   std::min(tree[b].count, n - tree[b].count);
        });
        cuts.resize(max_cuts);
    }
    std::vector<uint8_t> selected(n);
    for (int round = 0; round < rounds; ++round) {
        bool moved = false;
        for (int node : cuts) {
            std::fill(selected.begin(), selected.end(), 0);
            mark_leaves(tree, node, selected);
            Profile a, b;
            std::vector<Step> old_path;
            split_profile(alignment, selected, a, b, old_path, seqs, group_of_row);
            const size_t size = a.columns.size() * b.columns.size();
            if (!size || size > budget || size > dense_evidence_limit) continue;
            budget -= size;
            const auto projected = project_evidence(a, b, anchors ? *anchors : seqs,
                                                     evidence);
            if (!projected.total) continue;
            const MergeScores scoring{a, b, projected, params};
            const auto path = profile_path(a, b, params.gap, scoring, true);
            if (path != old_path && score_path(path, scoring) > score_path(old_path, scoring) + 1e-4) {
                alignment = apply_path(std::move(a), std::move(b), path);
                moved = true;
            }
        }
        if (!moved || budget == 0) break;
        std::reverse(cuts.begin(), cuts.end());
    }
    return alignment;
}

} // namespace sw
