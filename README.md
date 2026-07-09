# MotifDiscover

Metaheuristic motif discovery in DNA sequences. Finds a length-L motif position in each input sequence that maximizes conservation across all sequences, scored under four objectives (nucleotide identity, nucleotide similarity, amino-acid identity, amino-acid similarity).

## Algorithms

Each algorithm has a single-objective version and a multi-objective (non-dominated sorting / Pareto) version.

| Folder | Algorithm                   | Single-objective | Multi-objective (NS) |
|--------|-----------------------------|-------------------|------------------------|
| GA     | Genetic Algorithm           | `ga.py`           | `nsga.py`              |
| GW     | Grey Wolf Optimizer         | `gw.py`           | `nsgw.py`              |
| TR     | Trader  Algorithm           | `tr.py`           | `nstr.py`              |
| WC     | World Competitive Contests Algorithm | `wc.py`           | `nswc.py`              |
| WO     | Whale Optimization          | `wo.py`           | `nswo.py`              |

## Scoring functions

Defined in `scoring_functions_and_helpers.py` (single objective) and `multi_objective_functions.py` (all four at once, for the NS variants):

- `nuc`: identical nucleotide consensus
- `nuc_subs`: nucleotide consensus weighted by transition/transversion similarity
- `aa`: identical amino-acid consensus (motif translated to protein)
- `aa_physicochemical`: amino-acid consensus weighted by BLOSUM62 similarity

## Datasets

Located in `Datasets/`. Each file is one sequence per line.

## Usage

Run any algorithm's `.py` file directly, e.g.:

```
cd GA
python ga.py
```

Edit the `if __name__ == "__main__":` block at the bottom of each file to change the input dataset (`FP`), motif length (`L`), population size, iterations, and number of runs.

Output files (best solutions, convergence history, Pareto fronts) are written to a `Solutions/` folder inside each algorithm's directory.
