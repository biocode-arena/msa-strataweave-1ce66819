#pragma once

#include "guide.hpp"
#include "profile.hpp"
#include <type_traits>
#include <utility>

namespace sw {

struct PairParameters {
    float temperature = 0.29f;
    float match_bias = 0.13f;
    float short_open = 0.029f;
    float short_extend = 0.53f;
    float long_open = 0.0016f;
    float long_extend = 0.958f;
    float terminal_decay = 0.994f;
    float detached_end = 0.055f;
    float sparse_min = 0.014f;
    float remote_matrix = 0.8f;
    float gap_context = 0.62f;
    float miqs_mix = 0.68f;
};

struct Link {
    int column;
    float probability;
};

struct SparseRows {
    std::vector<size_t> offset;
    std::vector<Link> links;

    size_t length() const { return offset.size() - 1; }
};

struct PairEvidence {
    SparseRows ab, ba;
    float confidence = 0;
    float identity = 0;

    bool present() const { return !ab.offset.empty(); }
};

inline SparseRows transpose(const SparseRows& source, size_t width) {
    SparseRows dest;
    dest.offset.resize(width + 1);
    dest.links.resize(source.links.size());
    for (const auto& e : source.links) ++dest.offset[e.column + 1];
    std::partial_sum(dest.offset.begin(), dest.offset.end(), dest.offset.begin());
    auto next = dest.offset;
    for (size_t i = 0; i < source.length(); ++i) {
        for (size_t k = source.offset[i]; k < source.offset[i + 1]; ++k) {
            const auto& e = source.links[k];
            dest.links[next[e.column]++] = {static_cast<int>(i), e.probability};
        }
    }
    return dest;
}

struct PairModel {
    PairParameters parameters;
    std::array<std::array<float, letters>, letters> emission;

    explicit PairModel(PairParameters p) : parameters(p) {
        for (int i = 0; i < letters; ++i)
            for (int j = 0; j < letters; ++j)
                emission[i][j] = std::exp(p.temperature * ((1.0f - p.miqs_mix) *
                    ((1.0f - p.remote_matrix) * blosum[i][j] + p.remote_matrix * (2.0f / 3.0f) * blosum45[i][j])
                    + p.miqs_mix * (2.0f / 3.0f) * miqs[i][j]) + p.match_bias);
    }
};

inline double posterior_at_large_scale(double f, double b, double normalizer, int exponent) {
    int fe = 0, be = 0;
    const double fm = std::frexp(f, &fe);
    const double bm = std::frexp(b, &be);
    return std::ldexp(fm * bm * normalizer, fe + be + exponent);
}

template <typename Scalar, typename EmissionRow, typename Identical>
PairEvidence path_posterior(int m, int n, const PairParameters& p, const EmissionRow& emissions,
                            const Identical& is_identical, const std::vector<float>& gap_a,
                            const std::vector<float>& gap_b,
                            const std::vector<Interval>& band = {}) {
    PairEvidence result;
    result.ab.offset.resize(m + 1);
    if (!m || !n) {
        result.ba.offset.resize(n + 1);
        return result;
    }
    auto bounds = [&](int i) -> std::pair<int, int> {
        if (band.empty()) return {0, n - 1};
        const auto [low, high] = band[i + 1];
        return {std::max(0, static_cast<int>(low) - 1), static_cast<int>(high) - 1};
    };
    std::vector<size_t> row_offset(m + 1);
    for (int i = 0; i < m; ++i) {
        const auto [first, last] = bounds(i);
        row_offset[i + 1] = row_offset[i] + last - first + 1;
    }
    std::vector<Scalar> forward(row_offset.back());
    std::vector<int> scale(m);
    std::vector<Scalar> decay(std::max(m, n) + 1, 1.0);
    for (size_t i = 1; i < decay.size(); ++i) decay[i] = decay[i - 1] * p.terminal_decay;
    std::vector<Scalar> prev_m(n + 1), curr_m(n + 1), prev_sum(n + 1), curr_sum(n + 1);
    std::vector<Scalar> y_short(n + 1), y_long(n + 1);
    std::vector<float> b_short(n), b_long(n);
    for (int j = 0; j < n; ++j) {
        b_short[j] = p.short_open * gap_b[j];
        b_long[j] = p.long_open * gap_b[j];
    }
    constexpr bool extended = std::is_same_v<Scalar, double>;
    constexpr Scalar threshold = extended ? 0x1p360 : 0x1p80;
    constexpr Scalar shrink = extended ? 0x1p-300 : 0x1p-72;
    constexpr int exponent_step = extended ? 300 : 72;
    double partition = 0.0;
    Scalar unit = 1.0f;
    int partition_exponent = 0;
    int prev_first = 1, prev_last = n;
    for (int i = 1; i <= m; ++i) {
        const auto [lo, hi] = bounds(i - 1);
        const int first = lo + 1, last = hi + 1;
        auto clear = [&](int from, int to) {
            std::fill(prev_m.begin() + from, prev_m.begin() + to, 0.0f);
            std::fill(prev_sum.begin() + from, prev_sum.begin() + to, 0.0f);
            std::fill(y_short.begin() + from, y_short.begin() + to, 0.0f);
            std::fill(y_long.begin() + from, y_long.begin() + to, 0.0f);
        };
        if (first - 1 < prev_first) clear(first - 1, prev_first);
        if (last > prev_last) clear(prev_last + 1, last + 1);
        curr_m[first - 1] = 0.0f;
        scale[i - 1] = partition_exponent;
        const auto emit = emissions(i - 1);
        const float short_x = p.short_open * gap_a[i - 1];
        const float long_x = p.long_open * gap_a[i - 1];
        Scalar x_short = 0.0, x_long = 0.0;
        const Scalar entry = unit * (i == 1 ? 1.0 : decay[i - 1] * p.detached_end);
        const Scalar entry_edge = unit * decay[i - 1];
        const Scalar exit = (i == m ? 1.0 : decay[m - i] * p.detached_end);
        Scalar max_value = 0.0;
        auto* fm = forward.data() + row_offset[i - 1];
        for (int j = first; j <= last; ++j) {
            const Scalar start = j == 1 ? entry_edge : entry * decay[j - 1];
            const Scalar finish = j == n ? decay[m - i] : exit * decay[n - j];
            const Scalar match = emit(j - 1) * (prev_sum[j - 1] + start);
            y_short[j] = b_short[j - 1] * prev_m[j] + p.short_extend * y_short[j];
            y_long[j] = b_long[j - 1] * prev_m[j] + p.long_extend * y_long[j];
            x_short = short_x * curr_m[j - 1] + p.short_extend * x_short;
            x_long = long_x * curr_m[j - 1] + p.long_extend * x_long;
            curr_m[j] = fm[j - first] = match;
            const Scalar sum = (match + y_short[j] + y_long[j]) + (x_short + x_long);
            curr_sum[j] = sum;
            partition += match * finish;
            max_value = std::max(max_value, sum);
        }
        if (max_value > threshold || partition > threshold) {
            for (int j = first; j <= last; ++j) {
                curr_m[j] *= shrink;
                curr_sum[j] *= shrink;
                y_short[j] *= shrink;
                y_long[j] *= shrink;
            }
            partition *= shrink;
            unit *= shrink;
            partition_exponent += exponent_step;
        }
        curr_m.swap(prev_m);
        curr_sum.swap(prev_sum);
        prev_first = first;
        prev_last = last;
    }
    if (!(partition > 0.0) || !std::isfinite(partition)) {
        result.ba.offset.resize(n + 1);
        return result;
    }

    std::fill(y_short.begin(), y_short.end(), 0.0);
    std::fill(y_long.begin(), y_long.end(), 0.0);
    std::fill(prev_sum.begin(), prev_sum.end(), 0.0);
    curr_sum[n] = 0.0f;
    prev_first = 0;
    prev_last = n - 1;
    unit = 1.0;
    int backward_exponent = 0;
    double squared = 0.0, identical = 0.0, mass = 0.0;
    const double normalizer = 1.0 / partition;
    result.ab.links.reserve(5 * static_cast<size_t>(std::min(m, n)));
    for (int i = m - 1; i >= 0; --i) {
        const auto [first, last] = bounds(i);
        auto clear = [&](int from, int to) {
            std::fill(prev_sum.begin() + from, prev_sum.begin() + to, 0.0f);
            std::fill(y_short.begin() + from, y_short.begin() + to, 0.0f);
            std::fill(y_long.begin() + from, y_long.begin() + to, 0.0f);
        };
        if (first < prev_first) clear(first, prev_first);
        if (last + 1 > prev_last) clear(prev_last + 1, last + 2);
        const auto emit = emissions(i);
        const float short_x = p.short_open * gap_a[i];
        const float long_x = p.long_open * gap_a[i];
        Scalar x_short = 0.0, x_long = 0.0;
        Scalar max_value = 0.0;
        const Scalar exit = unit * (i == m - 1 ? 1.0 : decay[m - 1 - i] * p.detached_end);
        const Scalar exit_edge = unit * decay[m - 1 - i];
        const auto* fm = forward.data() + row_offset[i];
        const int exponent = scale[i] + backward_exponent - partition_exponent;
        const bool typical_scale = std::abs(exponent) < 450;
        const double factor = typical_scale ? std::ldexp(normalizer, exponent) : 0.0;
        const double minimum_product = typical_scale ? p.sparse_min / factor : 0.0;
        for (int j = last; j >= first; --j) {
            const Scalar finish = j == n - 1 ? exit_edge : exit * decay[n - 1 - j];
            const Scalar diagonal = prev_sum[j + 1];
            const Scalar back = (finish + diagonal)
                             + (short_x * x_short + long_x * x_long)
                             + (b_short[j] * y_short[j] + b_long[j] * y_long[j]);
            y_short[j] = diagonal + p.short_extend * y_short[j];
            y_long[j] = diagonal + p.long_extend * y_long[j];
            x_short = diagonal + p.short_extend * x_short;
            x_long = diagonal + p.long_extend * x_long;
            const Scalar weighted = back * emit(j);
            curr_sum[j] = weighted;
            max_value = std::max(max_value, weighted);
            double post;
            if (typical_scale) {
                const double comparable = static_cast<double>(fm[j - first]) * back;
                if (comparable < minimum_product) continue;
                post = comparable * factor;
            } else {
                post = posterior_at_large_scale(fm[j - first], back, normalizer, exponent);
                if (post < p.sparse_min) continue;
            }
            const float probability = static_cast<float>(std::min(1.0, post));
            result.ab.links.push_back({j, probability});
            mass += probability;
            squared += probability * probability;
            if (is_identical(i, j)) identical += probability;
        }
        result.ab.offset[i] = result.ab.links.size();
        if (max_value > threshold) {
            for (int j = first; j <= last; ++j) {
                curr_sum[j] *= shrink;
                y_short[j] *= shrink;
                y_long[j] *= shrink;
            }
            unit *= shrink;
            backward_exponent += exponent_step;
        }
        curr_sum.swap(prev_sum);
        prev_first = first;
        prev_last = last;
    }
    const size_t links = result.ab.links.size();
    std::reverse(result.ab.links.begin(), result.ab.links.end());
    for (auto& offset : result.ab.offset) offset = links - offset;
    result.ba = transpose(result.ab, n);
    const double extent = 0.85 * std::min(m, n) + 0.15 * std::max(m, n);
    result.confidence = static_cast<float>(squared / extent);
    result.identity = static_cast<float>(identical / std::max(mass, 1.0));
    return result;
}
inline std::vector<float> site_gap_weights(const Sequence& sequence, float strength) {
    constexpr float flexibility[] = {
        -0.18f, 0.02f, 0.6f, 0.57f, -0.85f, 0.09f, -0.06f, 0.9f,
         0.16f,-0.7f,-0.57f,0.07f,-0.46f,-0.8f,0.36f,0.54f,0.1f,-0.92f,
        -0.64f,-0.6f,0.59f,0.01f,0.0f,0.0f
    };
    std::vector<float> weights(sequence.codes.size(), 1.0f);
    if (!strength || weights.size() <= 1) return weights;
    const int last = static_cast<int>(weights.size()) - 1;
    auto prop = [&](int i) { return flexibility[sequence.codes[std::clamp(i, 0, last)]]; };
    for (int i = 0; i <= last; ++i) {
        const float score = (prop(i) + prop(i + 1)) * 0.32f +
                     (prop(i - 1) + prop(i + 2)) * 0.13f + (prop(i - 2) + prop(i + 3)) * 0.05f;
        weights[i] = std::exp(strength * score);
    }
    return weights;
}

inline PairEvidence pair_posterior(const Sequence& a, const Sequence& b, const PairModel& model) {
    const auto get_row = [&](int i) {
        const auto* row = model.emission[a.codes[i]].data();
        return [&, row](int j) { return row[b.codes[j]]; };
    };
    const auto identity = [&](int i, int j) { return a.codes[i] == b.codes[j]; };
    std::vector<Interval> band;
    if (std::min(a.codes.size(), b.codes.size()) >= 180)
        band = alignment_band(a.codes, b.codes, 8000000, true);
    const auto left_gaps = site_gap_weights(a, model.parameters.gap_context);
    const auto right_gaps = site_gap_weights(b, model.parameters.gap_context);
    if (band.empty() && std::max(a.codes.size(), b.codes.size()) > 340) {
        return path_posterior<double>(a.codes.size(), b.codes.size(), model.parameters, get_row,
                                      identity, left_gaps, right_gaps, band);
    }
    return path_posterior<float>(a.codes.size(), b.codes.size(), model.parameters, get_row,
                                identity, left_gaps, right_gaps, band);
}

struct ModelColumn {
    std::array<float, dimensions> frequencies{};
    std::array<float, dimensions> odds{};
    std::array<float, dimensions> ancestor{};
    std::array<float, dimensions> ancestor_odds{};
    int code = -1;
    int pure = -1;
};

struct ProfileTrack {
    std::vector<ModelColumn> columns;
    std::vector<int> positions;
    std::vector<float> gap_weights;
};

inline ProfileTrack model_track(const Profile& profile, const PairModel& model, float min_occupancy) {
    constexpr float bg[] = {0.074f,0.052f,0.045f,0.054f,0.025f,0.034f,0.054f,0.074f,0.026f,0.068f,
                            0.099f,0.058f,0.025f,0.047f,0.039f,0.057f,0.051f,0.013f,0.032f,0.073f};
    const float depth = std::min(0.50f, 0.28f + 0.055f * std::log1p(static_cast<float>(profile.rows.size())));
    ProfileTrack out;
    for (size_t pos = 0; pos < profile.columns.size(); ++pos) {
        const auto& col = profile.columns[pos];
        if (col.occupancy < min_occupancy || col.consensus < 0) continue;
        out.positions.push_back(static_cast<int>(pos));
        auto& track = out.columns.emplace_back();
        track.code = col.consensus;
        track.pure = col.symbol;
        const float inv = 1.0f / col.occupancy;
        for (int i = 0; i < letters; ++i) {
            const float freq = col.frequencies[i] * inv;
            track.frequencies[i] = freq;
            if (freq == 0) continue;
            for (int j = 0; j < letters; ++j) {
                track.odds[j] += freq * static_cast<float>(model.emission[i][j]);
            }
        }
        float sum = 0;
        for (int i = 0; i < 20; ++i) {
            auto likelihood = std::exp(depth * col.scores[i] * inv);
            track.ancestor_odds[i] = likelihood;
            track.ancestor[i] = likelihood * bg[i];
            sum += track.ancestor[i];
        }
        for (int i = 0; i < 20; ++i) {
            track.ancestor_odds[i] /= sum;
            track.ancestor[i] /= sum;
        }
        const float boundary = profile.boundaries[pos + 1];
        out.gap_weights.push_back(1.0f + 0.60f * (1.0f - boundary));
    }
    return out;
}

inline PairEvidence profile_posterior(const ProfileTrack& a, const ProfileTrack& b,
                                      PairParameters parameters, float ancestral_mix) {
    const float ancestor_scale = ancestral_mix * std::exp(parameters.match_bias);
    const auto row = [&](int i) {
        return [&, i](int j) {
            const auto& y = b.columns[j];
            const auto& first = a.columns[i];
            float match = 0, ancestor = 0;
            if (first.pure >= 0) {
                match = y.odds[first.pure];
            } else if (y.pure >= 0) {
                match = first.odds[y.pure];
            } else {
                #pragma omp simd reduction(+:match)
                for (int k = 0; k < dimensions; ++k) match += first.frequencies[k] * y.odds[k];
            }
            #pragma omp simd reduction(+:ancestor)
            for (int k = 0; k < dimensions; ++k) ancestor += first.ancestor[k] * y.ancestor_odds[k];
            return (1.0f - ancestral_mix) * match + ancestor_scale * ancestor;
        };
    };
    const size_t m = a.columns.size(), n = b.columns.size();
    const auto identity = [&](int i, int j) { return a.columns[i].code == b.columns[j].code; };
    std::vector<Interval> band;
    if (std::min(m, n) >= 180) {
        std::vector<int> first, second;
        first.reserve(m);
        second.reserve(n);
        for (const auto& col : a.columns) first.push_back(col.code);
        for (const auto& col : b.columns) second.push_back(col.code);
        band = alignment_band(first, second, 8000000, true);
    }
    std::vector<float> emissions(m * n);
    for (size_t i = 0; i < m; ++i) {
        const auto compute = row(i);
        const auto [low, high] = band.empty() ? Interval{1, n} : band[i + 1];
        const size_t first = std::max(size_t{1}, low);
        for (size_t j = first; j <= high; ++j) emissions[i * n + j - 1] = compute(j - 1);
    }
    const auto get_row = [&](int i) {
        const auto* values = emissions.data() + i * n;
        return [values](int j) { return values[j]; };
    };
    if (std::max(m, n) > 340) {
        return path_posterior<double>(m, n, parameters, get_row, identity, a.gap_weights, b.gap_weights, band);
    }
    return path_posterior<float>(m, n, parameters, get_row, identity, a.gap_weights, b.gap_weights, band);
}

class Evidence {
public:
    const int n;
    std::vector<PairEvidence> pairs;

    explicit Evidence(int count) : n(count), pairs(static_cast<size_t>(n) * (n - 1) / 2) {}

    size_t index(int a, int b) const {
        const size_t high = std::max(a, b);
        return high * (high - 1) / 2 + std::min(a, b);
    }

    const PairEvidence& pair(int a, int b) const { return pairs[index(a, b)]; }

    const SparseRows& oriented(int a, int b) const {
        const auto& entry = pair(a, b);
        return a < b ? entry.ab : entry.ba;
    }
};

struct ConsistencyParameters {
    float direct = 0.40f;
    float threshold = 0.011f;
    int passes = 2;
    int bridge_limit = 12;
};

inline PairEvidence relax_pair(int a, int b, const Evidence& evidence,
                               const std::vector<Sequence>& seqs, ConsistencyParameters params) {
    const auto& raw = evidence.pair(a, b);
    const auto& incoming = raw.ab;
    PairEvidence out;
    out.confidence = raw.confidence;
    out.identity = raw.identity;
    const size_t m = incoming.length(), n = raw.ba.length();
    out.ab.offset.resize(m + 1);
    out.ab.links.reserve(incoming.links.size());
    std::vector<float> line(n, 0.0f);
    std::vector<int> touched;
    touched.reserve(std::min<size_t>(n, 350));
    struct Bridge {
        float weight;
        const SparseRows* first;
        const SparseRows* second;
    };
    std::vector<Bridge> intermediaries;
    for (int c = 0; c < evidence.n; ++c) {
        if (c == a || c == b) continue;
        const auto& ac = evidence.pair(a, c);
        const auto& cb = evidence.pair(c, b);
        if (!ac.present() || !cb.present()) continue;
        const float reliable = std::sqrt(ac.confidence * cb.confidence);
        const float weight = seqs[c].weight * (0.03f + reliable);
        intermediaries.push_back({weight, &evidence.oriented(a, c), &evidence.oriented(c, b)});
    }
    if (intermediaries.empty()) return raw;
    if (static_cast<int>(intermediaries.size()) > params.bridge_limit) {
        std::partial_sort(intermediaries.begin(), intermediaries.begin() + params.bridge_limit,
                          intermediaries.end(),
                          [](const auto& x, const auto& y) { return x.weight > y.weight; });
        intermediaries.resize(params.bridge_limit);
    }
    float weight_total = 0;
    for (const auto& bridge : intermediaries) weight_total += bridge.weight;
    const float direct = params.direct;
    for (auto& bridge : intermediaries) bridge.weight *= (1.0f - direct) / weight_total;
    for (size_t i = 0; i < m; ++i) {
        for (size_t k = incoming.offset[i]; k < incoming.offset[i + 1]; ++k) {
            const auto& ab = incoming.links[k];
            line[ab.column] = direct * ab.probability;
            touched.push_back(ab.column);
        }
        for (const auto& bridge : intermediaries) {
            const auto& ac = *bridge.first;
            const auto& cb = *bridge.second;
            for (size_t k = ac.offset[i]; k < ac.offset[i + 1]; ++k) {
                const auto& link = ac.links[k];
                const float f = bridge.weight * link.probability;
                for (size_t t = cb.offset[link.column]; t < cb.offset[link.column + 1]; ++t) {
                    const auto& other = cb.links[t];
                    auto& cell = line[other.column];
                    if (cell == 0) touched.push_back(other.column);
                    cell += f * other.probability;
                }
            }
        }
        auto store = [&](int j) {
            if (line[j] >= params.threshold) out.ab.links.push_back({j, line[j]});
            line[j] = 0.0f;
        };
        if (touched.size() * 6 >= n) {
            for (size_t j = 0; j < n; ++j) store(j);
        } else {
            std::sort(touched.begin(), touched.end());
            for (int j : touched) store(j);
        }
        touched.clear();
        out.ab.offset[i + 1] = out.ab.links.size();
    }
    out.ba = transpose(out.ab, n);
    return out;
}

inline void compute_evidence(Evidence& evidence, const std::vector<Sequence>& seqs,
                             const std::vector<std::pair<int, int>>& edges, const PairModel& model,
                             ConsistencyParameters params, int threads,
                             const std::vector<ProfileTrack>* tracks = nullptr) {
    if (edges.size() <= 18) {
        size_t cells = 0;
        for (const auto& [a, b] : edges) cells += seqs[a].codes.size() * seqs[b].codes.size();
        if (cells < 160000) threads = 1;
    }
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1) if(threads > 1)
    for (size_t e = 0; e < edges.size(); ++e) {
        const auto [a, b] = edges[e];
        auto& raw = evidence.pairs[evidence.index(a, b)];
        if (tracks) {
            raw = profile_posterior((*tracks)[a], (*tracks)[b], model.parameters, 0.24f);
        } else {
            raw = pair_posterior(seqs[a], seqs[b], model);
        }
    }
    for (int pass = 0; pass < params.passes; ++pass) {
        std::vector<PairEvidence> next(evidence.pairs.size());
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1) if(threads > 1)
        for (size_t e = 0; e < edges.size(); ++e) {
            const auto [a, b] = edges[e];
            next[evidence.index(a, b)] = relax_pair(a, b, evidence, seqs, params);
        }
        evidence.pairs.swap(next);
    }
}

inline std::vector<int> column_map(const Row& row, size_t length) {
    std::vector<int> map;
    map.reserve(length);
    for (size_t i = 0; i < row.aligned.size(); ++i)
        if (row.aligned[i] != '-') map.push_back(static_cast<int>(i));
    return map;
}

struct PosteriorScoring {
    float substitution = 0.018f;
    float offset = 0.016f;
    float log_average = 0.0f;
    GapCosts gap = {0.065f, 0.0018f, 0.25f};
};

constexpr size_t dense_evidence_limit = 12000000;

struct ProjectedEvidence {
    std::vector<float> score;
    std::vector<std::vector<Link>> sparse;
    float total = 0.0f;

    std::vector<std::pair<int, int>> anchors(size_t width) const {
        if (sparse.empty() || !total) return {};
        std::vector<int> reverse_best(width, -1);
        std::vector<float> reverse_probability(width, 0.0f);
        std::vector<std::pair<int, int>> candidates;
        const float threshold = 0.11f * total;
        for (int i = 0; i < static_cast<int>(sparse.size()) - 1; ++i) {
            int best = -1;
            float weight = threshold;
            for (const auto& link : sparse[i]) {
                if (link.column + 1 == static_cast<int>(width)) continue;
                if (link.probability > weight) {
                    best = link.column;
                    weight = link.probability;
                }
                if (link.probability > reverse_probability[link.column]) {
                    reverse_probability[link.column] = link.probability;
                    reverse_best[link.column] = i;
                }
            }
            if (best >= 0) candidates.emplace_back(i + 1, best + 1);
        }
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [&](const auto& pair) {
            return reverse_best[pair.second - 1] != pair.first - 1;
        }), candidates.end());
        return ordered_seeds(candidates);
    }
};

inline ProjectedEvidence project_evidence(const Profile& a, const Profile& b,
                                          const std::vector<Sequence>& seqs,
                                          const Evidence& evidence) {
    const size_t m = a.columns.size(), n = b.columns.size();
    if (!m || !n) return {};
    ProjectedEvidence projected;
    const bool dense = m <= dense_evidence_limit / n;
    if (dense) projected.score.resize(m * n);
    else projected.sparse.resize(m);
    size_t sparse_entries = 0;
    const auto& rows_a = a.anchors.empty() ? a.rows : a.anchors;
    const auto& rows_b = b.anchors.empty() ? b.rows : b.anchors;
    std::vector<std::vector<int>> maps_b;
    maps_b.reserve(rows_b.size());
    for (const auto& row : rows_b) maps_b.push_back(column_map(row, seqs[row.id].raw.size()));
    for (const auto& row : rows_a) {
        auto map_a = column_map(row, seqs[row.id].raw.size());
        for (size_t j = 0; j < rows_b.size(); ++j) {
            const auto id = rows_b[j].id;
            if (!evidence.pair(row.id, id).present()) continue;
            const auto& sparse = evidence.oriented(row.id, id);
            if (sparse.links.empty()) continue;
            const float w = seqs[row.id].weight * seqs[id].weight;
            projected.total += w;
            const auto& map_b = maps_b[j];
            for (size_t k = 0; k < map_a.size(); ++k) {
                const size_t col_a = map_a[k];
                auto* row_scores = dense ? projected.score.data() + col_a * n : nullptr;
                if (!dense) {
                    sparse_entries += sparse.offset[k + 1] - sparse.offset[k];
                    if (sparse_entries > 8000000) return {};
                }
                for (size_t l = sparse.offset[k]; l < sparse.offset[k + 1]; ++l) {
                    const auto& link = sparse.links[l];
                    const int col_b = map_b[link.column];
                    if (dense) row_scores[col_b] += w * link.probability;
                    else projected.sparse[col_a].push_back({col_b, w * link.probability});
                }
            }
        }
    }
    if (!dense) {
        for (auto& row : projected.sparse) {
            std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.column < b.column; });
            size_t kept = 0;
            for (const auto link : row) {
                if (kept && row[kept - 1].column == link.column)
                    row[kept - 1].probability += link.probability;
                else
                    row[kept++] = link;
            }
            row.resize(kept);
        }
    }
    return projected;
}

struct MergeScores {
    const Profile& a;
    const Profile& b;
    const ProjectedEvidence& projected;
    PosteriorScoring params;

    float norm() const { return 1.0f / projected.total; }

    float cell(size_t i, size_t j, float evidence) const {
        const auto& ca = a.columns[i];
        const auto& cb = b.columns[j];
        float substitution = dot(ca, cb);
        if (params.log_average) {
            substitution += params.log_average * (log_average(ca, cb) - substitution);
        }
        return evidence + params.substitution * substitution - params.offset * ca.occupancy * cb.occupancy;
    }

    void operator()(size_t i, size_t first, size_t last, float* out) const {
        const size_t n = b.columns.size();
        const float factor = norm();
        if (projected.sparse.empty()) {
            const auto* row = projected.score.data() + i * n;
            for (size_t j = first; j < last; ++j) out[j] = cell(i, j, factor * row[j]);
        } else {
            for (size_t j = first; j < last; ++j) out[j] = cell(i, j, 0.0f);
            const auto& row = projected.sparse[i];
            auto link = std::lower_bound(row.begin(), row.end(), static_cast<int>(first),
                            [](const Link& left, int right) { return left.column < right; });
            for (; link != row.end() && link->column < static_cast<int>(last); ++link)
                out[link->column] += factor * link->probability;
        }
    }
};

inline Profile posterior_merge(Profile a, Profile b, const std::vector<Sequence>& seqs,
                               const Evidence& evidence, PosteriorScoring params) {
    const auto projected = project_evidence(a, b, seqs, evidence);
    if (projected.total == 0) return substitution_merge(std::move(a), std::move(b));
    const MergeScores scoring{a, b, projected, params};
    const auto path = profile_path(a, b, params.gap, scoring, true, projected.anchors(b.columns.size()));
    return apply_path(std::move(a), std::move(b), path);
}

} // namespace sw
