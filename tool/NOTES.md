# StrataWeave 0.1.0

## Algorithm

StrataWeave aligns one protein family on the CPU. It collapses identical ungapped sequences during computation, downweights sequences with many close neighbors, and expands duplicates under their original FASTA headers at output.

### Guide and pair evidence

The initial guide distances combine presence-based overlap of exact amino-acid trigrams and reduced-alphabet spaced four-residue words. The overlap estimate subtracts the expected random intersection and accounts for unequal sequence lengths. A nearest-neighbor chain constructs an average-linkage tree. For sequence pairs with a computed posterior, the guide distance also uses the squared mass of the pair's match probabilities and its posterior-weighted identity. For small families with weak evidence, the program also evaluates a neighbor-joining guide with a stronger gap-opening penalty and chooses the progressive alignment with the higher weighted residue-pair objective.

The forward–backward model sums the weights of paths containing residue matches and two affine gap classes in each direction. Its match emission odds use a blend of MIQS, BLOSUM45 and BLOSUM62 on a common scale. The short gap class has opening weight 0.029 and extension weight 0.53. The long class has opening weight 0.0016 and extension weight 0.958. Gap openings also depend on local residue flexibility. Soft starts and ends permit unmatched terminal sequence on either side. Power-of-two scaling keeps the path sums numerically stable, using double precision for long, unbanded comparisons.

Sparse matrices retain probable residue correspondences. Consistency relaxation blends 40% of the current direct evidence with 60% of the evidence composed through intermediate sequences. It uses at most 12 bridges per pair, weighted by sequence redundancy and the two bridge legs' confidence. Smaller full-pair runs use two passes. Larger full-pair runs and the clade path use one pass.

### Profile alignment and scale

Each progressive merge projects its sequence-pair evidence onto profile-column pairs. The match score combines this evidence with a substitution and occupancy term. The dynamic program uses affine costs, discounts a gap opening at a discontinuous profile boundary, and charges less for terminal gaps. When pair evidence is unavailable, the profile score combines weighted BLOSUM62 with an approximation to log-average substitution odds. This fallback uses short and long affine gap classes. Refinement partitions the alignment along guide-tree edges, removes all-gap columns within each side, and accepts realignments that improve the cross-split objective.

The full-pair path is used for at most 145 distinct sequences and 21,500 total residues. Larger inputs use a frontier of the word-distance tree to build clade profiles in parallel. Small, internally diverse clades can use a local pair library within a separate work budget. The clade profiles supply residue frequencies at sufficiently occupied columns. Cross-clade posteriors combine expected substitution odds with an amino-acid compatibility term integrated over a putative shared ancestor. The clade guide, consistency pass, and a limited set of refinement cuts coordinate the merge of all original rows.

Unique matching six-residue words supply a dynamic-programming band when enough ordered matches span both inputs. Oversized column-pair matrices can retain sparse evidence and use its reciprocal peaks to guide a bounded search. Pair computation and refinement have explicit cell budgets. OpenMP distributes distance calculations, posterior computations, consistency passes and independent tree branches among the requested CPU threads.

## Workflow

`./align/build.sh` compiles the C++17 program using GCC and OpenMP. `./align/run.sh INPUT.fasta OUTPUT.afa THREADS` reads one protein FASTA and writes an aligned FASTA in input record order. The runner locates the executable relative to its own directory. The tool builds and runs offline.

| Stage | Source |
| --- | --- |
| Read FASTA, collapse duplicate sequences, select the alignment path and write FASTA | `main.cpp` |
| Encode residues and supply substitution coefficients | `protein.hpp` |
| Compute distances and construct guide trees | `guide.hpp` |
| Schedule progressive merges, clade construction and refinement | `engine.hpp` |
| Compute and relax pair posteriors, then project evidence onto columns | `posterior.hpp` |
| Build weighted profiles and perform dynamic programming and traceback | `profile.hpp` |
| Find ordered anchors and define bands | `band.hpp` |
| Score candidate alignments and realign guide-tree cuts | `refine.hpp` |

## References

- Henikoff and Henikoff, 1992. Amino acid substitution matrices from protein blocks. [PNAS](https://doi.org/10.1073/pnas.89.22.10915) and [BLOSUM45 coefficient table](https://www.ncbi.nlm.nih.gov/IEB/ToolBox/CPP_DOC/doxyhtml/sm__blosum45_8c_source.html).
- Yamada and Tomii, 2014. Revisiting amino acid substitution matrices for identifying distantly related proteins. [Bioinformatics](https://doi.org/10.1093/bioinformatics/btt694) and [integer MIQS coefficient table](https://gitlab.com/mcfrith/last/-/raw/main/data/MIQS.mat).
- Gotoh, 1990. Optimal sequence alignment allowing for long gaps. [Bulletin of Mathematical Biology](https://pubmed.ncbi.nlm.nih.gov/2165832/).
- Durbin, Eddy, Krogh and Mitchison, 1998. Pairwise alignment using HMMs. [Biological Sequence Analysis](https://doi.org/10.1017/CBO9780511790492.005).
- Do, Mahabhashyam, Brudno and Batzoglou, 2005. Probabilistic consistency-based multiple sequence alignment. [Genome Research](https://doi.org/10.1101/gr.2821705).
- Saitou and Nei, 1987. The neighbor-joining method. [Molecular Biology and Evolution](https://doi.org/10.1093/oxfordjournals.molbev.a040454).
- von Öhsen, Sommer and Zimmer, 2003. Profile-profile alignment for protein structure prediction. [Pacific Symposium on Biocomputing](https://psb.stanford.edu/psb-online/proceedings/psb03/vonohsen.pdf).

## Development results

All measurements used the eight supplied `../dev/mini` families and the official `score_run` function. The collection contains 832 scored reference columns and has at most 14 sequences per family. Wall time is the sum of the eight runner invocations. Peak RSS is the largest individual runner RSS reported by Linux `wait4`. Timing excludes compilation and scoring.

| Configuration | Threads | Mean TC | Mean SP | Wall time (s) | Peak RSS (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial substitution-only progressive baseline | 8 | 0.293509 | 0.528122 | 0.283305 | Unmeasured |
| Final build, default mode | 8 | 0.549933 | 0.761094 | 0.842570 | 30,520 |
| Final build, default mode | 1 | 0.549933 | 0.761094 | 1.721225 | 17,704 |
| Final source with the clade path forced and a target of eight clades | 8 | 0.508437 | 0.718266 | 0.486145 | 32,020 |

The baseline run recorded wall time and scores before per-process memory collection was added. The final 1-thread and 8-thread runs produced byte-identical alignments and passed every integrity check. Family BB11002 had TC 0 with SP 0.737395 in both runs. Model and gap settings were evaluated against this small development collection, so these scores include development-set selection effects. The forced clade configuration tests the execution path on the same eight families.

### Build and measurement commands

Commands below were run from the writable working directory. The first block rebuilt from a separate copy of the submission source.

```sh
mkdir -p dev-release
cp align/*.hpp align/main.cpp align/NOTES.md align/tool.json align/build.sh align/run.sh dev-release/
./dev-release/build.sh
python measure-dev.py ./dev-release/run.sh dev-output 8
python measure-dev.py ./dev-release/run.sh dev-one-thread-output 1
diff -qr dev-output dev-one-thread-output
```

The development measurement driver contained the following code.

```python
from pathlib import Path
import json
import os
import runpy
import sys
import time

runner, destination, threads = sys.argv[1:]
dev = Path("../dev/mini")
out = Path(destination)
score_run = runpy.run_path("../score.py")["score_run"]
wall_s = 0.0
peak_rss_kib = 0
for family in sorted(dev.iterdir()):
    result = out / family.name / "out.afa"
    result.parent.mkdir(parents=True, exist_ok=True)
    command = [runner, str(family / "in.fasta"), str(result), threads]
    start = time.perf_counter()
    pid = os.posix_spawn(runner, command, os.environ)
    _, status, usage = os.wait4(pid, 0)
    wall_s += time.perf_counter() - start
    if os.waitstatus_to_exitcode(status):
        raise RuntimeError(f"{family.name}: aligner exited with status {status}")
    peak_rss_kib = max(peak_rss_kib, usage.ru_maxrss)
score = score_run(dev, out, dev, None)
assert not score["failed"], score
print(json.dumps({"wall_s": wall_s, "peak_rss_kib": peak_rss_kib, **score}, sort_keys=True))
```

The baseline was built with `./align/build.sh` and measured with `python dev-check.py dev-baseline 8`. That driver used `subprocess.run` and `time.perf_counter` around each runner invocation and called `score_run(dev, out, dev, None)` after the collection finished.

The clade measurement used the following modified source copy. The final posterior implementation was recopied before compilation.

```sh
mkdir -p dev-scale-src
cp align/main.cpp align/*.hpp align/build.sh align/run.sh dev-scale-src/
sed -i 's/constexpr size_t full_length_limit = 21500;/constexpr size_t full_length_limit = 0;/' dev-scale-src/main.cpp
sed -i '/const int group_count = std::clamp/,+1c\            const int group_count = 8;' dev-scale-src/main.cpp
cp align/posterior.hpp dev-scale-src/
./dev-scale-src/build.sh
python measure-dev.py ./dev-scale-src/run.sh dev-scale-output 8
```

A separate sanitizer build lowered the dense-matrix limits to cover sparse projection and bounded search on the supplied families. AddressSanitizer and UndefinedBehaviorSanitizer reported no errors, and all eight outputs passed the official integrity checks.

```sh
mkdir -p dev-check-sanitized
cp align/main.cpp align/*.hpp dev-check-sanitized/
sed -i 's/constexpr size_t full_length_limit = 21500;/constexpr size_t full_length_limit = 0;/' dev-check-sanitized/main.cpp
sed -i '/const int group_count = std::clamp/,+1c\            const int group_count = 8;' dev-check-sanitized/main.cpp
sed -i 's/dense_evidence_limit = 12000000/dense_evidence_limit = 15000/' dev-check-sanitized/posterior.hpp
sed -i 's/constexpr size_t limit = 16000000/constexpr size_t limit = 30000/' dev-check-sanitized/profile.hpp
g++ -std=c++17 -O1 -g -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie dev-check-sanitized/main.cpp -o dev-check-sanitized/strataweave
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 python dev-check.py dev-sanitized-output 8 ./dev-check-sanitized/strataweave
```

## Limits

StrataWeave supports protein FASTA input on the CPU. It preserves residue order within each record. Repeated domains, long insertions, remote paralogs and unrelated outliers can produce ambiguous correspondences. The clade path can carry an early within-clade mistake into the final alignment. Bounded search can exclude a true path when usable sequence or posterior anchors are sparse.

The hidden collections' accuracy, runtime, and RAM use remain unmeasured because the collection inputs are unavailable during development. Behavior at 1,000 sequences is therefore unmeasured. Relative runtime and accuracy against the established tools are unmeasured because those tools are outside the supplied development environment.
