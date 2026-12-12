#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace sw {

struct Interval {
    size_t low, high;
};

inline std::vector<std::pair<int, int>> ordered_seeds(const std::vector<std::pair<int, int>>& matches) {
    std::vector<int> predecessor(matches.size(), -1), tails;
    for (int k = 0; k < static_cast<int>(matches.size()); ++k) {
        const auto tail = std::lower_bound(tails.begin(), tails.end(), matches[k].second,
                            [&](int index, int y) { return matches[index].second < y; });
        if (tail != tails.begin()) predecessor[k] = *(tail - 1);
        if (tail == tails.end()) tails.push_back(k);
        else *tail = k;
    }
    std::vector<std::pair<int, int>> chain;
    for (int k = tails.empty() ? -1 : tails.back(); k >= 0; k = predecessor[k])
        chain.push_back(matches[k]);
    std::reverse(chain.begin(), chain.end());
    auto adjacent = [](const auto& x, const auto& y) {
        return y.first - x.first <= 32 &&
            std::abs((y.second - x.second) - (y.first - x.first)) <= 4;
    };
    std::vector<std::pair<int, int>> supported;
    for (size_t k = 0; k < chain.size(); ++k) {
        if ((k && adjacent(chain[k - 1], chain[k])) ||
                (k + 1 < chain.size() && adjacent(chain[k], chain[k + 1])))
            supported.push_back(chain[k]);
    }
    return supported;
}

template <typename Code>
std::vector<std::pair<int, int>> compatible_seeds(const std::vector<Code>& a,
                                                  const std::vector<Code>& b) {
    using Seed = std::pair<uint32_t, int>;
    auto words = [](const std::vector<Code>& sequence) {
        std::vector<Seed> seeds;
        constexpr int word = 6;
        constexpr uint32_t mask = (1u << (word * 5)) - 1;
        uint32_t key = 0;
        int run = 0;
        for (int i = 0; i < static_cast<int>(sequence.size()); ++i) {
            const int code = sequence[i];
            run = code >= 0 && code < 20 ? run + 1 : 0;
            key = ((key << 5) | static_cast<uint32_t>(code & 31)) & mask;
            if (run >= word) seeds.emplace_back(key, i + 1 - word / 2);
        }
        std::sort(seeds.begin(), seeds.end());
        return seeds;
    };
    const auto aa = words(a);
    const auto bb = words(b);
    std::vector<std::pair<int, int>> matches;
    size_t i = 0, j = 0;
    while (i < aa.size() && j < bb.size()) {
        if (aa[i].first < bb[j].first) {
            ++i;
        } else if (aa[i].first > bb[j].first) {
            ++j;
        } else {
            const auto key = aa[i].first;
            const size_t first = i, second = j;
            while (i < aa.size() && aa[i].first == key) ++i;
            while (j < bb.size() && bb[j].first == key) ++j;
            if (i == first + 1 && j == second + 1)
                matches.emplace_back(aa[first].second, bb[second].second);
        }
    }
    std::sort(matches.begin(), matches.end());
    return ordered_seeds(matches);
}


inline std::vector<Interval> seed_band(size_t m, size_t n, std::vector<std::pair<int, int>> seeds,
                                       size_t limit, bool bounded) {
    seeds.insert(seeds.begin(), {0, 0});
    seeds.emplace_back(m, n);
    const size_t radius_limit = bounded ? std::max<size_t>(12, limit / (2 * (m + 1)))
                                         : 192;
    std::vector<Interval> band(m + 1);
    size_t preceding = 0, old_center = 0;
    for (size_t row = 0; row <= m; ++row) {
        while (seeds[preceding + 1].first < static_cast<int>(row)) ++preceding;
        const auto [ai, aj] = seeds[preceding];
        const auto [bi, bj] = seeds[preceding + 1];
        const size_t dx = bi - ai, dy = bj - aj;
        const size_t center = aj + dy * (row - ai) / dx;
        const size_t radius = std::min(radius_limit, (bounded ? 112 : 26) + (dx + dy) / 7);
        const size_t start = std::min(center, old_center);
        band[row] = {start > radius ? start - radius : 0,
                     std::min(n, std::max(center, old_center) + radius)};
        old_center = center;
    }
    return band;
}

template <typename Code>
std::vector<Interval> alignment_band(const std::vector<Code>& a, const std::vector<Code>& b,
                                     size_t limit, bool opportunistic) {
    const size_t m = a.size(), n = b.size();
    if (!m || !n) return {};
    const bool bounded = m > limit / n;
    if (!bounded && (!opportunistic || std::min(m, n) < 180)) return {};
    auto seeds = compatible_seeds(a, b);
    if (!bounded) {
        if (seeds.size() * 5 < std::min(m, n) ||
                seeds.back().first - seeds.front().first < 0.7 * m ||
                seeds.back().second - seeds.front().second < 0.7 * n)
            return {};
    }
    return seed_band(m, n, std::move(seeds), limit, bounded);
}

} // namespace sw
