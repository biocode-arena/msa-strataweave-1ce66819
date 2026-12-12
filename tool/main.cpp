#include "engine.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_map>

namespace sw {

std::vector<Sequence> read_fasta(const char* filename) {
    std::ifstream input(filename);
    if (!input) throw std::runtime_error("could not open input FASTA");
    std::string line;
    std::vector<Sequence> records;
    while (std::getline(input, line)) {
        const auto first = line.find_first_not_of(" \t\r\f\v");
        if (first == std::string::npos) continue;
        if (line[first] == '>') {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            records.emplace_back();
            records.back().header = line.substr(first + 1);
            continue;
        }
        if (records.empty()) throw std::runtime_error("sequence data precedes the first FASTA header");
        auto& record = records.back();
        const auto last = line.find_last_not_of(" \t\r\f\v");
        for (size_t i = first; i <= last; ++i) {
            const char c = static_cast<char>(std::toupper(static_cast<unsigned char>(line[i])));
            if (!gap(c)) record.raw.push_back(c);
        }
    }
    if (input.bad()) throw std::runtime_error("could not read input FASTA");
    if (records.empty()) throw std::runtime_error("input FASTA has no records");
    return records;
}

std::vector<Sequence> unique_sequences(const std::vector<Sequence>& records) {
    std::vector<Sequence> sequences;
    std::unordered_map<std::string, int> lookup;
    for (int i = 0; i < static_cast<int>(records.size()); ++i) {
        const auto& raw = records[i].raw;
        auto [it, inserted] = lookup.try_emplace(raw, sequences.size());
        if (inserted) {
            Sequence seq;
            seq.raw = raw;
            seq.codes.reserve(raw.size());
            for (unsigned char c : raw) seq.codes.push_back(residue(c));
            sequences.push_back(std::move(seq));
        }
        sequences[it->second].duplicates.push_back(i);
    }
    return sequences;
}

void write_fasta(const char* filename, const std::vector<Sequence>& records,
                 const std::vector<Sequence>& unique, const Profile& aln) {
    std::vector<const std::string*> rows(records.size());
    for (const auto& row : aln.rows)
        for (int duplicate : unique[row.id].duplicates) rows[duplicate] = &row.aligned;
    std::ofstream output(filename);
    if (!output) throw std::runtime_error("could not open output FASTA");
    for (size_t i = 0; i < records.size(); ++i) {
        output << '>' << records[i].header << '\n';
        const auto& row = *rows[i];
        output << row << '\n';
    }
    output.close();
    if (!output) throw std::runtime_error("could not write output FASTA");
}

} // namespace sw

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: run.sh input.fasta output.afa threads\n";
        return 2;
    }
    try {
        const int threads = std::max(1, std::stoi(argv[3]));
        const auto records = sw::read_fasta(argv[1]);
        auto unique = sw::unique_sequences(records);
        auto distances = sw::word_distances(unique, threads);
        sw::weight_sequences(unique, distances);
        const int n = static_cast<int>(unique.size());
        const size_t length = std::accumulate(unique.begin(), unique.end(), size_t{0},
                       [](size_t sum, const auto& seq) { return sum + seq.raw.size(); });
        const sw::PosteriorScoring score;
        const sw::PairModel model(sw::PairParameters{});
        sw::ConsistencyParameters consistency;
        constexpr float word_weight = 0.18f;
        constexpr size_t full_length_limit = 21500;
        sw::Profile alignment;
        if (n <= 145 && length <= full_length_limit) {
            consistency.passes = n <= 44 ? 2 : 1;
            alignment = sw::align_full(unique, std::move(distances), model, consistency, score,
                                       1, word_weight, threads, length <= 8500);
        } else {
            consistency.passes = 1;
            const double typical = static_cast<double>(length) / n;
            const double clade_budget = n > 300 ? 9800.0 : 12400.0;
            const int group_count = std::clamp(static_cast<int>(clade_budget / std::max(1.0, typical)),
                                               8, n > 300 ? 36 : 42);
            alignment = sw::align_clades(unique, std::move(distances), model, consistency, score,
                                         word_weight, threads, group_count, 5);
        }
        sw::write_fasta(argv[2], records, unique, alignment);
    } catch (const std::exception& error) {
        std::cerr << "StrataWeave: " << error.what() << '\n';
        return 1;
    }
}
