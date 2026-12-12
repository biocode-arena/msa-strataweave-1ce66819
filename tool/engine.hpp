#pragma once

#include "refine.hpp"

namespace sw {

inline void weight_sequences(std::vector<Sequence>& sequences, const std::vector<float>& distances) {
    const int n = static_cast<int>(sequences.size());
    for (int i = 0; i < n; ++i) {
        float neighbors = 1.0f;
        for (int j = 0; j < n; ++j) {
            if (i != j) {
                const float close = std::max(0.0f, 1.0f - distances[i * n + j] / 0.42f);
                neighbors += close * close;
            }
        }
        sequences[i].weight = 1.0f / std::sqrt(neighbors);
    }
}

inline void incorporate_distances(std::vector<float>& distances, const Evidence& evidence,
                                  const std::vector<std::pair<int, int>>& edges, float word_weight) {
    const int n = evidence.n;
    for (const auto& [a, b] : edges) {
        const auto& pair = evidence.pair(a, b);
        const float eps = 0.72f * std::sqrt(pair.confidence) + 0.28f * pair.identity;
        const float distance = word_weight * distances[a * n + b] + (1 - word_weight) * (1.0f - eps);
        distances[a * n + b] = distances[b * n + a] = distance;
    }
}

inline Profile progressive(const std::vector<Sequence>& seqs, const std::vector<GuideNode>& tree,
                           int root, int threads, const Evidence* evidence, PosteriorScoring score,
                           std::vector<Profile>* leaves = nullptr) {
    const auto& node = tree[root];
    if (node.left < 0) {
        if (leaves) return std::move((*leaves)[root]);
        return singleton(seqs[root], root, seqs);
    }
    Profile a, b;
    const bool spawn = threads > 1 && node.count >= 8;
    const int left = node.left;
    #pragma omp task shared(a, seqs, tree) if(spawn)
    a = progressive(seqs, tree, left, threads, evidence, score, leaves);
    b = progressive(seqs, tree, node.right, threads, evidence, score, leaves);
    #pragma omp taskwait
    if (evidence) return posterior_merge(std::move(a), std::move(b), seqs, *evidence, score);
    return substitution_merge(std::move(a), std::move(b));
}

inline std::vector<std::pair<int, int>> admissible_pairs(const std::vector<Sequence>& seqs,
                                                         size_t cell_budget) {
    const int n = static_cast<int>(seqs.size());
    std::vector<std::pair<int, int>> edges;
    for (int b = 1; b < n; ++b) {
        for (int a = 0; a < b; ++a) {
            const size_t cells = seqs[a].codes.size() * seqs[b].codes.size();
            if (cells <= 8000000 && cells <= cell_budget) {
                edges.emplace_back(a, b);
                cell_budget -= cells;
            }
        }
    }
    return edges;
}

inline Profile align_full(const std::vector<Sequence>& seqs, std::vector<float> distances,
                           const PairModel& model, ConsistencyParameters consistency,
                           PosteriorScoring score, int rounds, float word_weight, int threads,
                           bool consider_alternate) {
    Evidence evidence(static_cast<int>(seqs.size()));
    const auto edges = admissible_pairs(seqs, 300000000);
    compute_evidence(evidence, seqs, edges, model, consistency, threads);
    incorporate_distances(distances, evidence, edges, word_weight);
    auto tree = average_linkage(seqs, distances);
    std::vector<GuideNode> alternate;
    if (consider_alternate && seqs.size() >= 4 && seqs.size() <= 40) {
        float average_confidence = 0.0f;
        for (const auto& [a, b] : edges) average_confidence += evidence.pair(a, b).confidence;
        if (!edges.empty() && average_confidence < 0.50f * edges.size())
            alternate = neighbor_joining(seqs, std::move(distances));
    }
    Profile alignment, other;
    #pragma omp parallel num_threads(threads) if(threads > 1 && seqs.size() >= 8)
    {
        #pragma omp single
        {
            alignment = progressive(seqs, tree, static_cast<int>(tree.size()) - 1, threads, &evidence, score);
            if (!alternate.empty()) {
                auto scoring = score;
                scoring.gap.open *= 1.45f;
                scoring.offset *= 0.82f;
                other = progressive(seqs, alternate, static_cast<int>(alternate.size()) - 1,
                                    threads, &evidence, scoring);
            }
        }
    }
    if (!alternate.empty() && alignment_objective(other, seqs, evidence, score) >
                             alignment_objective(alignment, seqs, evidence, score)) {
        alignment = std::move(other);
        tree = std::move(alternate);
    }
    const size_t refinement_budget = seqs.size() <= 20 ? 19000000 : 26000000;
    return refine(std::move(alignment), seqs, tree, evidence, score, rounds, refinement_budget);
}

inline float clade_priority(const GuideNode& node) {
    if (node.left < 0) return -1.0f;
    return node.distance * (1.0f + 0.085f * std::log(static_cast<float>(node.count)));
}

inline std::vector<int> select_clades(const std::vector<GuideNode>& tree, int limit) {
    std::vector<int> clades{static_cast<int>(tree.size()) - 1};
    while (static_cast<int>(clades.size()) < limit) {
        auto best = std::max_element(clades.begin(), clades.end(), [&](int a, int b) {
            return clade_priority(tree[a]) < clade_priority(tree[b]);
        });
        const auto& node = tree[*best];
        if (node.left < 0 || (clades.size() >= 6 && node.distance < 0.18f)) break;
        *best = node.left;
        clades.push_back(node.right);
    }
    return clades;
}

inline void rescale_clade(const std::vector<GuideNode>& tree, int node, std::vector<Sequence>& seqs,
                           float factor) {
    if (tree[node].left < 0) {
        seqs[node].weight *= factor;
        return;
    }
    rescale_clade(tree, tree[node].left, seqs, factor);
    rescale_clade(tree, tree[node].right, seqs, factor);
}

inline float clade_weight(const std::vector<GuideNode>& tree, int node,
                          const std::vector<Sequence>& seqs) {
    if (tree[node].left < 0) return seqs[node].weight;
    return clade_weight(tree, tree[node].left, seqs) + clade_weight(tree, tree[node].right, seqs);
}

inline Sequence make_anchor(Profile& profile, int id) {
    Sequence anchor;
    std::string aligned;
    aligned.reserve(profile.columns.size());
    for (const auto& column : profile.columns) {
        if (column.occupancy >= 0.37f && column.consensus >= 0) {
            const char c = alphabet[column.consensus];
            anchor.codes.push_back(column.consensus);
            anchor.raw.push_back(c);
            aligned.push_back(c);
        } else {
            aligned.push_back('-');
        }
    }
    profile.anchors.push_back({id, std::move(aligned)});
    return anchor;
}

inline void list_leaves(const std::vector<GuideNode>& tree, int node, std::vector<int>& leaves) {
    if (tree[node].left < 0) {
        leaves.push_back(node);
    } else {
        list_leaves(tree, tree[node].left, leaves);
        list_leaves(tree, tree[node].right, leaves);
    }
}

inline Profile align_diverse_clade(const std::vector<Sequence>& seqs, const std::vector<int>& ids,
                                    const std::vector<float>& original_distances,
                                    const PairModel& model, ConsistencyParameters consistency,
                                    PosteriorScoring score, float word_weight) {
    const int n = static_cast<int>(ids.size());
    const size_t stride = seqs.size();
    std::vector<Sequence> local;
    std::vector<float> distances(static_cast<size_t>(n) * n);
    local.reserve(n);
    for (int i = 0; i < n; ++i) {
        local.push_back(seqs[ids[i]]);
        for (int j = 0; j < n; ++j) distances[i * n + j] = original_distances[ids[i] * stride + ids[j]];
    }
    consistency.passes = 1;
    const int refine_rounds = n >= 5 ? 1 : 0;
    auto profile = align_full(local, std::move(distances), model, consistency, score, refine_rounds,
                              word_weight, 1, 0);
    for (auto& row : profile.rows) row.id = ids[row.id];
    return profile;
}

inline Profile align_clades(std::vector<Sequence>& seqs, std::vector<float> distances,
                             const PairModel& model, ConsistencyParameters consistency,
                             PosteriorScoring score, float word_weight, int threads, int limit,
                             int refinement_cuts) {
    const auto tree = average_linkage(seqs, distances);
    const auto clades = select_clades(tree, limit);
    std::vector<std::vector<int>> members(clades.size());
    std::vector<int> membership(seqs.size());
    std::vector<uint8_t> align_locally(clades.size());
    size_t local_budget = 32000000;
    for (size_t k = 0; k < clades.size(); ++k) {
        const int root = clades[k];
        auto& ids = members[k];
        list_leaves(tree, root, ids);
        for (int id : ids) membership[id] = k;
        if (ids.size() >= 2 && ids.size() <= 14 && tree[root].distance >= 0.40f) {
            size_t cells = 0, length = 0;
            for (int id : ids) {
                const auto width = seqs[id].raw.size();
                cells += width * length;
                length += width;
            }
            if (cells <= 3300000 && cells <= local_budget) {
                align_locally[k] = 1;
                local_budget -= cells;
            }
        }
        const float weight = clade_weight(tree, root, seqs);
        rescale_clade(tree, root, seqs, std::pow(weight, -0.52f));
    }
    std::vector<Profile> groups(clades.size());
    std::vector<Sequence> anchors(clades.size());
    #pragma omp parallel num_threads(threads) if(threads > 1)
    {
        #pragma omp single
        for (size_t k = 0; k < clades.size(); ++k) {
            #pragma omp task firstprivate(k)
            {
                if (align_locally[k]) {
                    groups[k] = align_diverse_clade(seqs, members[k], distances, model, consistency,
                                                   score, word_weight);
                } else {
                    groups[k] = progressive(seqs, tree, clades[k], threads, nullptr, score);
                }
                anchors[k] = make_anchor(groups[k], k);
            }
        }
    }
    auto anchor_distances = word_distances(anchors, threads);
    weight_sequences(anchors, anchor_distances);
    Evidence evidence(static_cast<int>(anchors.size()));
    const auto edges = admissible_pairs(anchors, 125000000);
    std::vector<ProfileTrack> tracks;
    tracks.reserve(groups.size());
    for (const auto& group : groups) tracks.push_back(model_track(group, model, 0.37f));
    compute_evidence(evidence, anchors, edges, model, consistency, threads, &tracks);
    incorporate_distances(anchor_distances, evidence, edges, word_weight);
    const auto anchor_tree = average_linkage(anchors, std::move(anchor_distances));
    score.substitution = std::max(score.substitution, 0.027f);
    score.log_average = std::max(score.log_average, 0.45f);
    Profile alignment;
    #pragma omp parallel num_threads(threads) if(threads > 1)
    {
        #pragma omp single
        alignment = progressive(anchors, anchor_tree, static_cast<int>(anchor_tree.size()) - 1,
                                threads, &evidence, score, &groups);
    }
    if (refinement_cuts > 0) {
        alignment = refine(std::move(alignment), seqs, anchor_tree, evidence, score, 1, 7000000,
                           &anchors, &membership, refinement_cuts);
    }
    return alignment;
}

} // namespace sw
