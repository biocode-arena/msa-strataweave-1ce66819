#pragma once

#include "protein.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace sw {

struct Words {
    std::array<uint64_t, 125> exact{};
    std::array<uint64_t, 64> reduced{};
    int nexact = 0;
    int nreduced = 0;

    explicit Words(const std::vector<uint8_t>& codes) {
        constexpr uint8_t group[] = {0,1,2,3,4,2,3,5,1,6,6,1,6,7,5,0,0,7,7,6};
        for (size_t i = 2; i < codes.size(); ++i) {
            const int a = codes[i - 2], b = codes[i - 1], c = codes[i];
            if (std::max({a, b, c}) >= 20) continue;
            auto key = (a * 20 + b) * 20 + c;
            exact[key / 64] |= uint64_t{1} << (key % 64);
        }
        for (size_t i = 4; i < codes.size(); ++i) {
            const int a = codes[i - 4], b = codes[i - 3], c = codes[i - 1], d = codes[i];
            if (std::max({a, b, c, d}) >= 20) continue;
            auto key = ((group[a] * 8 + group[b]) * 8 + group[c]) * 8 + group[d];
            reduced[key / 64] |= uint64_t{1} << (key % 64);
        }
        for (auto w : exact) nexact += __builtin_popcountll(w);
        for (auto w : reduced) nreduced += __builtin_popcountll(w);
    }
};

template <size_t N>
inline float overlap(const std::array<uint64_t, N>& a, const std::array<uint64_t, N>& b,
                     int na, int nb) {
    if (!na || !nb) return 0;
    int common = 0;
    for (size_t i = 0; i < N; ++i) common += __builtin_popcountll(a[i] & b[i]);
    const float expected = static_cast<float>(na) * nb / (N * 64);
    const float scale = 0.85f * std::min(na, nb) + 0.15f * std::max(na, nb);
    return std::clamp((common - expected) / std::max(1.0f, scale - expected), 0.0f, 1.0f);
}

inline std::vector<float> word_distances(const std::vector<Sequence>& seqs, int threads) {
    const int n = static_cast<int>(seqs.size());
    std::vector<Words> words;
    words.reserve(n);
    for (const auto& s : seqs) words.emplace_back(s.codes);
    std::vector<float> distances(static_cast<size_t>(n) * n);
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 8) if(n > 32)
    for (int i = 1; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            const auto& a = words[i];
            const auto& b = words[j];
            const float ex = overlap(a.exact, b.exact, a.nexact, b.nexact);
            const float red = overlap(a.reduced, b.reduced, a.nreduced, b.nreduced);
            const float similarity = 0.77f * std::cbrt(ex) + 0.23f * std::sqrt(std::sqrt(red));
            distances[i * n + j] = distances[j * n + i] = 1.0f - similarity;
        }
    }
    return distances;
}

struct GuideNode {
    int left = -1;
    int right = -1;
    int count = 1;
    float distance = 0.0f;
};

inline std::vector<GuideNode> average_linkage(const std::vector<Sequence>& seqs,
                                             std::vector<float> distances) {
    const int n = static_cast<int>(seqs.size());
    std::vector<GuideNode> nodes(n);
    nodes.reserve(2 * n - 1);
    std::vector<int> cluster(n);
    std::iota(cluster.begin(), cluster.end(), 0);
    std::vector<int> chain;
    chain.reserve(n);
    while (static_cast<int>(nodes.size()) < 2 * n - 1) {
        if (chain.empty()) {
            chain.push_back(static_cast<int>(std::find_if(cluster.begin(), cluster.end(),
                         [](int id) { return id >= 0; }) - cluster.begin()));
        }
        int a = chain.back();
        int b = chain.size() > 1 ? chain[chain.size() - 2] : -1;
        float nearest = b >= 0 ? distances[a * n + b] : std::numeric_limits<float>::infinity();
        for (int c = 0; c < n; ++c) {
            if (c != a && cluster[c] >= 0 && distances[a * n + c] < nearest) {
                b = c;
                nearest = distances[a * n + c];
            }
        }
        if (chain.size() < 2 || b != chain[chain.size() - 2]) {
            chain.push_back(b);
            continue;
        }
        chain.resize(chain.size() - 2);
        if (a > b) std::swap(a, b);
        const auto& left = nodes[cluster[a]];
        const auto& right = nodes[cluster[b]];
        const int count = left.count + right.count;
        const float fraction = static_cast<float>(right.count) / count;
        for (int c = 0; c < n; ++c) {
            if (c == a || c == b || cluster[c] < 0) continue;
            const float d = distances[a * n + c] * (1 - fraction) + distances[b * n + c] * fraction;
            distances[a * n + c] = distances[c * n + a] = d;
        }
        const int id = static_cast<int>(nodes.size());
        nodes.push_back({cluster[a], cluster[b], count, nearest});
        cluster[a] = id;
        cluster[b] = -1;
    }
    return nodes;
}

// Neighbor joining supplies a second set of profile splits for short, difficult families.
inline std::vector<GuideNode> neighbor_joining(const std::vector<Sequence>& seqs,
                                               std::vector<float> distances) {
    const int n = static_cast<int>(seqs.size());
    std::vector<GuideNode> nodes(n);
    nodes.reserve(2 * n - 1);
    std::vector<int> active(n), cluster(n);
    std::iota(active.begin(), active.end(), 0);
    std::iota(cluster.begin(), cluster.end(), 0);
    std::vector<double> sums(n);
    while (active.size() > 1) {
        for (int a : active) {
            sums[a] = 0;
            for (int b : active) sums[a] += distances[a * n + b];
        }
        const double remaining = active.size() - 2;
        size_t first = 0, second = 1;
        double minimum = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < active.size(); ++i) {
            const int a = active[i];
            for (size_t j = 0; j < i; ++j) {
                const int b = active[j];
                const double score = remaining * distances[a * n + b] - sums[a] - sums[b];
                if (score < minimum) {
                    minimum = score;
                    first = j;
                    second = i;
                }
            }
        }
        const int a = active[first], b = active[second];
        const float between = distances[a * n + b];
        const auto& left = nodes[cluster[a]];
        const auto& right = nodes[cluster[b]];
        const int count = left.count + right.count;
        const int parent = static_cast<int>(nodes.size());
        nodes.push_back({cluster[a], cluster[b], count, between});
        cluster[a] = parent;
        active.erase(active.begin() + second);
        for (int c : active) {
            if (c == a) continue;
            const float d = std::max(0.0f, 0.5f * (distances[a * n + c] + distances[b * n + c] - between));
            distances[a * n + c] = distances[c * n + a] = d;
        }
    }
    return nodes;
}

} // namespace sw
