#pragma once

#include "band.hpp"
#include "protein.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <iterator>

namespace sw {

struct Row {
    int id;
    std::string aligned;
};

struct Column {
    std::array<float, dimensions> frequencies{};
    std::array<float, dimensions> scores{};
    std::array<float, dimensions> odds{};
    float occupancy = 0.0f;
    int symbol = -1;
    int consensus = -1;
};

struct Profile {
    std::vector<Row> rows;
    std::vector<Row> anchors;
    std::vector<Column> columns;
    std::vector<float> boundaries;
    float weight = 0;
};

inline const auto profile_odds = [] {
    std::array<std::array<float, letters>, letters> odds{};
    for (int i = 0; i < letters; ++i)
        for (int j = 0; j < letters; ++j) odds[i][j] = std::exp(0.26f * blosum[i][j]);
    return odds;
}();

inline void compute_columns(Profile& profile, const std::vector<Sequence>& sequences) {
    const size_t width = profile.rows.front().aligned.size();
    profile.columns.assign(width, {});
    profile.boundaries.assign(width + 1, 0.0f);
    profile.weight = 0;
    for (const auto& row : profile.rows) {
        const float w = sequences[row.id].weight;
        profile.weight += w;
        const size_t first = row.aligned.find_first_not_of('-');
        if (first == std::string::npos) continue;
        const size_t last = row.aligned.find_last_not_of('-');
        bool previous = false;
        for (size_t c = first; c <= last; ++c) {
            const auto letter = row.aligned[c];
            const bool present = letter != '-';
            if (present) {
                profile.columns[c].frequencies[residue(letter)] += w;
                profile.columns[c].occupancy += w;
            }
            if (c > first && present && previous) profile.boundaries[c] += w;
            previous = present;
        }
    }
    const float inv = 1.0f / profile.weight;
    for (size_t c = 0; c < width; ++c) {
        auto& col = profile.columns[c];
        col.occupancy *= inv;
        profile.boundaries[c] *= inv;
        float maximum = 0;
        for (int i = 0; i < letters; ++i) {
            col.frequencies[i] *= inv;
            if (col.frequencies[i] > maximum) {
                col.consensus = i;
                maximum = col.frequencies[i];
            }
        }
        if (maximum >= 0.99999f * col.occupancy) col.symbol = col.consensus;
        for (int i = 0; i < letters; ++i) {
            const float f = col.frequencies[i];
            if (f == 0) continue;
            for (int j = 0; j < letters; ++j) {
                col.scores[j] += f * blosum[i][j];
                col.odds[j] += f * profile_odds[i][j];
            }
        }
    }
}

inline Profile singleton(const Sequence& seq, int id, const std::vector<Sequence>& sequences) {
    Profile p;
    p.rows.push_back({id, seq.raw});
    compute_columns(p, sequences);
    return p;
}

enum Step : uint8_t { Both, Left, Right };

inline std::vector<Row> expand_rows(const std::vector<Row>& rows, const std::vector<Step>& path,
                                    Step skip) {
    std::vector<Row> expanded;
    expanded.reserve(rows.size());
    for (const auto& row : rows) {
        std::string newrow;
        newrow.reserve(path.size());
        size_t c = 0;
        for (Step step : path) newrow.push_back(step == skip ? '-' : row.aligned[c++]);
        expanded.push_back({row.id, std::move(newrow)});
    }
    return expanded;
}

inline void join_rows(std::vector<Row>& target, std::vector<Row> right) {
    target.insert(target.end(), std::make_move_iterator(right.begin()), std::make_move_iterator(right.end()));
}

inline Profile apply_path(Profile a, Profile b, const std::vector<Step>& path) {
    Profile ret;
    ret.rows = expand_rows(a.rows, path, Right);
    join_rows(ret.rows, expand_rows(b.rows, path, Left));
    ret.anchors = expand_rows(a.anchors, path, Right);
    join_rows(ret.anchors, expand_rows(b.anchors, path, Left));
    ret.weight = a.weight + b.weight;
    const float wa = a.weight / ret.weight, wb = b.weight / ret.weight;
    ret.columns.resize(path.size());
    ret.boundaries.resize(path.size() + 1);
    size_t i = 0, j = 0;
    const Column empty;
    Step previous = Left;
    for (size_t c = 0; c < path.size(); ++c) {
        auto& o = ret.columns[c];
        const bool take_a = path[c] != Right, take_b = path[c] != Left;
        const Column& x = take_a ? a.columns[i] : empty;
        const Column& y = take_b ? b.columns[j] : empty;
        o.occupancy = wa * x.occupancy + wb * y.occupancy;
        float maximum = 0;
        for (int k = 0; k < letters; ++k) {
            o.frequencies[k] = wa * x.frequencies[k] + wb * y.frequencies[k];
            o.scores[k] = wa * x.scores[k] + wb * y.scores[k];
            o.odds[k] = wa * x.odds[k] + wb * y.odds[k];
        }
        for (int k = 0; k < letters; ++k) {
            if (o.frequencies[k] > maximum) {
                o.consensus = k;
                maximum = o.frequencies[k];
            }
        }
        if (maximum >= 0.99999f * o.occupancy) o.symbol = o.consensus;
        if (c && take_a && previous != Right) ret.boundaries[c] += wa * a.boundaries[i];
        if (c && take_b && previous != Left) ret.boundaries[c] += wb * b.boundaries[j];
        i += take_a;
        j += take_b;
        previous = path[c];
    }
    return ret;
}

inline std::vector<int> consensus_codes(const Profile& profile) {
    std::vector<int> codes;
    codes.reserve(profile.columns.size());
    for (const auto& column : profile.columns)
        codes.push_back(column.occupancy >= 0.45f ? column.consensus : -1);
    return codes;
}

inline float dot(const Column& a, const Column& b) {
    if (a.symbol >= 0) return a.occupancy * b.scores[a.symbol];
    if (b.symbol >= 0) return b.occupancy * a.scores[b.symbol];
    float score = 0;
    #pragma omp simd reduction(+:score)
    for (int k = 0; k < dimensions; ++k) score += a.frequencies[k] * b.scores[k];
    return score;
}

inline float log_average(const Column& a, const Column& b) {
    float same = 0;
    if (a.symbol >= 0) {
        same = a.occupancy * b.odds[a.symbol];
    } else if (b.symbol >= 0) {
        same = b.occupancy * a.odds[b.symbol];
    } else {
        #pragma omp simd reduction(+:same)
        for (int k = 0; k < dimensions; ++k) same += a.frequencies[k] * b.odds[k];
    }
    const float chance = a.occupancy * b.occupancy;
    return (2.0f / 0.26f) * chance * (same - chance) / (same + chance);
}

struct GapCosts {
    float open = 8.4f;
    float extend = 0.55f;
    float terminal = 0.22f;
    float long_open = 0.0f;
    float long_extend = 0.0f;
};

template <bool long_gaps, typename MatchRow>
std::vector<Step> profile_path_impl(const Profile& a, const Profile& b, GapCosts costs,
                               const MatchRow& fill_scores, const std::vector<Interval>& band) {
    const size_t m = a.columns.size(), n = b.columns.size(), stride = n + 1;
    if (!m) return std::vector<Step>(n, Right);
    if (!n) return std::vector<Step>(m, Left);
    const float unreachable = -1e30f;
    auto bounds = [&](size_t row) -> Interval {
        return band.empty() ? Interval{0, n} : band[row];
    };
    std::vector<size_t> row_offset(m + 2);
    for (size_t i = 0; i <= m; ++i) {
        const auto [low, high] = bounds(i);
        row_offset[i + 1] = row_offset[i] + high + 1 - low;
    }
    std::vector<uint8_t> trace(row_offset.back());
    std::vector<float> previous(stride, unreachable), best(stride, unreachable);
    std::vector<float> vertical(stride, unreachable);
    std::vector<float> vertical_long(long_gaps ? stride : 0, unreachable);
    std::vector<float> matches(n), open_base(stride), extend_base(stride);
    for (size_t j = 1; j < n; ++j) {
        open_base[j] = costs.open * (0.22f + 0.78f * b.boundaries[j]);
        extend_base[j] = costs.extend * (0.65f + 0.35f * b.boundaries[j]);
    }
    open_base[0] = open_base[n] = costs.open * costs.terminal;
    extend_base[0] = extend_base[n] = costs.extend * costs.terminal;
    const float lv_open = long_gaps ? costs.long_open / costs.open : 0.0f;
    const float lv_ext = long_gaps ? costs.long_extend / costs.extend : 0.0f;
    float short_terminal = 0.0f, long_terminal = 0.0f;
    previous[0] = 0;
    for (size_t j = 1; j <= bounds(0).high; ++j) {
        const float occ = b.columns[j - 1].occupancy;
        const float cost = j == 1 ? costs.open : costs.extend;
        short_terminal -= costs.terminal * cost * occ;
        previous[j] = short_terminal;
        trace[j] = Right | 16;
        if constexpr (long_gaps) {
            long_terminal -= costs.terminal * (j == 1 ? costs.long_open : costs.long_extend) * occ;
            if (long_terminal > short_terminal) {
                previous[j] = long_terminal;
                trace[j] = (Right + 2) | 64;
            }
        }
    }
    short_terminal = long_terminal = 0.0f;
    for (size_t i = 1; i <= m; ++i) {
        const auto [low, high] = bounds(i);
        const auto [prev_low, prev_high] = bounds(i - 1);
        const size_t first = std::max(size_t{1}, low);
        fill_scores(i - 1, first - 1, high, matches.data());
        const auto clear_stale = [&](size_t from, size_t to) {
            std::fill(previous.begin() + from, previous.begin() + to, unreachable);
            std::fill(vertical.begin() + from, vertical.begin() + to, unreachable);
            if constexpr (long_gaps)
                std::fill(vertical_long.begin() + from, vertical_long.begin() + to, unreachable);
        };
        if (first - 1 < prev_low) clear_stale(first - 1, prev_low);
        if (high > prev_high) clear_stale(prev_high + 1, high + 1);
        const auto* bcols = b.columns.data();
        const float ao = a.columns[i - 1].occupancy;
        const float boundary = a.boundaries[i];
        const float hopen = i == m ? costs.open * costs.terminal
                                   : costs.open * (0.22f + 0.78f * boundary);
        const float hextend = i == m ? costs.extend * costs.terminal
                                     : costs.extend * (0.65f + 0.35f * boundary);
        uint8_t* tr = trace.data() + row_offset[i];
        short_terminal -= costs.terminal * (i == 1 ? costs.open : costs.extend) * ao;
        if constexpr (long_gaps)
            long_terminal -= costs.terminal * (i == 1 ? costs.long_open : costs.long_extend) * ao;
        if (low == 0) {
            best[0] = short_terminal;
            tr[0] = Left | 8;
            if constexpr (long_gaps) {
                if (long_terminal > short_terminal) {
                    best[0] = long_terminal;
                    tr[0] = (Left + 2) | 32;
                }
            }
        } else {
            best[low - 1] = unreachable;
        }
        float horizontal = unreachable, horizontal_long = unreachable;
        for (size_t j = first; j <= high; ++j) {
            const float bo = bcols[j - 1].occupancy;
            const float diag = previous[j - 1] + matches[j - 1];
            const float vo = previous[j] - open_base[j] * ao;
            const float ve = vertical[j] - extend_base[j] * ao;
            const float ho = best[j - 1] - hopen * bo;
            const float he = horizontal - hextend * bo;
            vertical[j] = std::max(vo, ve);
            horizontal = std::max(ho, he);
            uint8_t flags = (ve >= vo ? 8 : 0) | (he >= ho ? 16 : 0);
            const bool prefer_left = vertical[j] >= horizontal;
            float winner = prefer_left ? vertical[j] : horizontal;
            uint8_t state = prefer_left ? Left : Right;
            if constexpr (long_gaps) {
                const float lvo = previous[j] - open_base[j] * ao * lv_open;
                const float lve = vertical_long[j] - extend_base[j] * ao * lv_ext;
                const float lho = best[j - 1] - hopen * bo * lv_open;
                const float lhe = horizontal_long - hextend * bo * lv_ext;
                vertical_long[j] = std::max(lvo, lve);
                horizontal_long = std::max(lho, lhe);
                flags |= (lve >= lvo ? 32 : 0) | (lhe >= lho ? 64 : 0);
                if (vertical_long[j] > winner) {
                    winner = vertical_long[j];
                    state = Left + 2;
                }
                if (horizontal_long > winner) {
                    winner = horizontal_long;
                    state = Right + 2;
                }
            }
            const bool use_match = diag >= winner;
            best[j] = use_match ? diag : winner;
            tr[j - low] = flags | (use_match ? 0 : state);
        }
        best.swap(previous);
    }
    std::vector<Step> path;
    path.reserve(m + n);
    size_t i = m, j = n;
    int state = Both;
    while (i || j) {
        if (!i || !j) {
            path.insert(path.end(), i ? i : j, i ? Left : Right);
            break;
        }
        const uint8_t entry = trace[row_offset[i] + j - bounds(i).low];
        if (state == Both) state = entry & 7;
        if (state == Left || state == Left + 2) {
            path.push_back(Left);
            --i;
        } else if (state == Right || state == Right + 2) {
            path.push_back(Right);
            --j;
        } else {
            path.push_back(Both);
            --i;
            --j;
        }
        if (!(entry & (4u << state))) state = Both;
    }
    std::reverse(path.begin(), path.end());
    return path;
}

template <typename MatchRow>
std::vector<Step> profile_path(const Profile& a, const Profile& b, GapCosts costs,
                               const MatchRow& fill_scores, bool fast = false,
                               std::vector<std::pair<int, int>> anchors = {}) {
    const auto m = a.columns.size(), n = b.columns.size();
    constexpr size_t limit = 16000000;
    std::vector<Interval> band;
    if (n && !anchors.empty()) {
        band = seed_band(m, n, std::move(anchors), limit, m > limit / n);
    } else if (n && (m > limit / n || (fast && std::min(m, n) >= 180))) {
        band = alignment_band(consensus_codes(a), consensus_codes(b), limit, fast);
    }
    if (costs.long_open) return profile_path_impl<true>(a, b, costs, fill_scores, band);
    return profile_path_impl<false>(a, b, costs, fill_scores, band);
}

inline Profile substitution_merge(Profile a, Profile b) {
    const GapCosts costs{8.4f, 0.71f, 0.29f, 15.0f, 0.12f};
    auto path = profile_path(a, b, costs, [&](size_t i, size_t first, size_t last, float* out) {
        const auto& ca = a.columns[i];
        for (size_t j = first; j < last; ++j) {
            const auto& cb = b.columns[j];
            out[j] = 0.55f * dot(ca, cb) + 0.45f * log_average(ca, cb) +
                     0.13f * ca.occupancy * cb.occupancy;
        }
    }, true);
    return apply_path(std::move(a), std::move(b), path);
}

} // namespace sw
