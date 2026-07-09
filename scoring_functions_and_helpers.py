import numpy as np
from multiprocessing import Pool, cpu_count

# Standard DNA codon table: maps each 3-letter DNA codon to its amino-acid
# one-letter code. "*" marks the three stop codons. Used by translate() to turn
# a DNA motif into a protein string for the amino-acid-based scoring schemes.
CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# The four DNA bases, used as the candidate "consensus" symbols when scoring a
# nucleotide column with a similarity matrix.
_NUC_LABELS = ["A", "T", "C", "G"]

# A small nucleotide similarity matrix. Identical bases score 1.0; the two
# biological transition pairs (A<->G purines, C<->T pyrimidines) score a partial
# 0.5 because they are chemically similar; all transversions score 0. This lets
# a column reward "near matches" rather than only exact matches.
_NUC_SUBS_MATRIX = {
    ("A", "A"): 1,   ("A", "T"): 0,   ("A", "C"): 0,   ("A", "G"): 0.5,
    ("T", "A"): 0,   ("T", "T"): 1,   ("T", "C"): 0.5, ("T", "G"): 0,
    ("C", "A"): 0,   ("C", "T"): 0.5, ("C", "C"): 1,   ("C", "G"): 0,
    ("G", "A"): 0.5, ("G", "T"): 0,   ("G", "C"): 0,   ("G", "G"): 1,
}

# Amino-acid labels in the row/column order of the lower-triangular BLOSUM62
# table below. The index of an amino acid here matches its row and column index
# in _BLOSUM62_LOWER_ROWS. (BLOSUM62 = BLOcks SUbstitution Matrix, 62% identity.)
_BLOSUM62_LABELS = [
    "C", "S", "T", "P", "A", "G", "N", "D", "E", "Q",
    "H", "R", "K", "M", "I", "L", "V", "F", "Y", "W",
]

# BLOSUM62 substitution matrix stored as its lower triangle (row i has i+1
# entries, columns 0..i). Positive values mean the two amino acids substitute
# for each other favourably; negatives mean an unlikely/penalised substitution.
# _build_blosum62() mirrors this into a full symmetric lookup dict.
_BLOSUM62_LOWER_ROWS = [
    [9],
    [-1,  4],
    [-1,  1,  5],
    [-3, -1, -1,  7],
    [ 0,  1,  0, -1,  4],
    [-3,  0, -2, -2,  0,  6],
    [-3,  1,  0, -2, -2,  0,  6],
    [-3,  0, -1, -1, -2, -1,  1,  6],
    [-4,  0, -1, -1, -1, -2,  0,  2,  5],
    [-3,  0, -1, -1, -1, -2,  0,  0,  2,  5],
    [-3, -1, -2, -2, -2, -2,  1, -1,  0,  0,  8],
    [-3, -1, -1, -2, -1, -2,  0, -2,  0,  1,  0,  5],
    [-3,  0, -1, -1, -1, -2,  0, -1,  1,  1, -1,  2,  5],
    [-1, -1, -1, -2, -1, -3, -2, -3, -2,  0, -2, -1, -1,  5],
    [-1, -2, -1, -3, -1, -4, -3, -3, -3, -3, -3, -3, -3,  1,  4],
    [-1, -2, -1, -3, -1, -4, -3, -4, -3, -2, -3, -2, -2,  2,  2,  4],
    [-1, -2,  0, -2,  0, -3, -3, -3, -2, -2, -3, -3, -2,  1,  3,  1,  4],
    [-2, -2, -2, -4, -2, -3, -3, -3, -3, -3, -1, -3, -3,  0,  0,  0, -1,  6],
    [-2, -2, -2, -3, -2, -3, -2, -3, -2, -1,  2, -2, -2, -1, -1, -1, -1,  3,  7],
    [-2, -3, -2, -4, -3, -2, -4, -4, -3, -2, -2, -3, -3, -1, -3, -2, -3,  1,  2, 11],
]


def _build_blosum62():
    # Expand the lower-triangular table into a full {(aa_i, aa_j): score} dict
    # keyed by both orderings so lookups are order-independent and symmetric.
    mat = {}
    for i, row in enumerate(_BLOSUM62_LOWER_ROWS):
        for j, val in enumerate(row):
            aa_i = _BLOSUM62_LABELS[i]  # amino acid for this row
            aa_j = _BLOSUM62_LABELS[j]  # amino acid for this column
            # Diagonal (self-match) is forced to 5 here instead of the table's
            # native self-scores, giving every identical pairing a uniform reward.
            effective = 5 if i == j else val
            mat[(aa_i, aa_j)] = effective  # store both (i,j) and (j,i)...
            mat[(aa_j, aa_i)] = effective  # ...so the matrix is symmetric.
    return mat

# Build the symmetric BLOSUM62 lookup once at import time.
BLOSUM62 = _build_blosum62()

def read_txt_and_return_lines(filename):
    # Load a dataset file: one sequence per line, uppercased, blank lines dropped.
    with open(filename, "r") as f:
        return [line.strip().upper() for line in f if line.strip()]


def translate(dna):
    # Translate a DNA string into amino acids, reading non-overlapping codons
    # left to right. Any codon not in the table (e.g. containing an unknown base)
    # becomes 'X'. The range stops at len-2 so only complete triplets are read;
    # a trailing 1-2 leftover bases are ignored.
    aa = ''
    for i in range(0, len(dna) - 2, 3):
        aa += CODON_TABLE.get(dna[i:i + 3], 'X')
    return aa


def get_motifs(candidate, sequences, L):
    # A "candidate" is one start position per sequence (the search variable).
    # This slices the length-L window (L = motif length) out of each sequence at
    # its chosen start, yielding the list of motifs whose mutual agreement the
    # scoring functions evaluate.
    return [sequences[j][int(candidate[j]):int(candidate[j]) + L]
            for j in range(len(sequences))]


def _column_consensus_score(rows, num_cols):
    # Sum, over each aligned column, the count of the single most frequent symbol
    # in that column. This is the "consensus" / column-agreement score: perfectly
    # conserved columns contribute len(rows); fully divergent columns contribute
    # 1. Higher total means the motifs line up better.
    total = 0
    for k in range(num_cols):
        counts = {}
        for row in rows:
            v = row[k]                          # symbol of this row at column k
            counts[v] = counts.get(v, 0) + 1    # tally symbol frequencies
        total += max(counts.values()) if counts else 0  # add the majority count
    return total


def score_nuc(motifs, L):
    # Objective "nuc": plain nucleotide consensus over the L (motif-length)
    # columns. Rewards exact base matches across the motifs.
    return _column_consensus_score(motifs, L)


def score_nuc_subs(motifs, L):
    # Objective "nuc_subs": nucleotide agreement weighted by chemical similarity.
    # For each column, try every base as the consensus and keep the highest
    # achievable similarity sum; near-matches (transitions) earn partial credit
    # via _NUC_SUBS_MATRIX instead of exact-match-only.
    total = 0.0
    for k in range(L):  # L = motif length = number of nucleotide columns
        col = [m[k] for m in motifs if k < len(m)]  # column k across all motifs
        best = 0.0
        for consensus_char in _NUC_LABELS:
            # Similarity of this column against a hypothetical consensus base.
            s = sum(_NUC_SUBS_MATRIX.get((consensus_char, ch), 0) for ch in col)
            if s > best:
                best = s
        total += best  # best-scoring consensus base for this column
    return total


def score_aa(motifs, L):
    # Objective "aa": translate each motif to protein (aa = amino acid), then take
    # the amino-acid consensus. aa_len = L // 3 codons (L = motif length); if L < 3
    # there are no full codons so the score is 0.
    aa_len = L // 3
    if aa_len == 0:
        return 0
    aa_motifs = [translate(m) for m in motifs]
    return _column_consensus_score(aa_motifs, aa_len)


def score_aa_physicochemical(motifs, L):
    # Objective "aa_physicochemical": like score_aa (aa = amino acid) but the
    # agreement is scored with BLOSUM62 so biochemically similar amino acids earn
    # partial credit. For each codon column, pick the consensus amino acid that
    # maximises the BLOSUM62 similarity sum against the observed column.
    aa_len = L // 3  # number of complete codons in a length-L motif
    if aa_len == 0:
        return 0.0
    aa_motifs = [translate(m) for m in motifs]
    total = 0.0
    for k in range(aa_len):
        col = [m[k] for m in aa_motifs if k < len(m)]  # kth amino acid per motif
        best = float("-inf")
        for consensus_char in _BLOSUM62_LABELS:
            # BLOSUM62 similarity of this column against a candidate consensus aa.
            s = sum(BLOSUM62.get((consensus_char, ch), 0) for ch in col)
            if s > best:
                best = s
        # Guard the empty-column case (best stayed -inf) by contributing 0.
        total += best if best != float("-inf") else 0.0
    return total


# Registry mapping the string names used by the callers to the four scoring
# functions above, so an objective can be selected by key at run time.
SCORE_FUNCS = {
    'nuc':      score_nuc,
    'nuc_subs':    score_nuc_subs,
    'aa':       score_aa,
    'aa_physicochemical': score_aa_physicochemical,
}

# --- Parallel-scoring scaffolding -------------------------------------------
# Each worker process caches the immutable inputs (sequences, motif length L, and
# the chosen scoring function) in these module-level globals, set once when the
# pool starts, so they are not re-pickled and re-sent with every task.
_worker_sequences = None
_worker_L         = None
_worker_score_fn  = None


def _pool_init(sequences, L, score_fn_name):
    # Pool initializer: runs once per worker to stash the shared, read-only data
    # into that worker's globals. L = motif length.
    global _worker_sequences, _worker_L, _worker_score_fn
    _worker_sequences = sequences
    _worker_L         = L
    _worker_score_fn  = SCORE_FUNCS[score_fn_name]  # resolve name -> function


def _score_worker(chromosome):
    # Task run in a worker: extract the motifs for one candidate solution (a vector of
    # start positions) and score them with the pool's configured objective.
    # Returns a single scalar fitness.
    motifs = get_motifs(chromosome, _worker_sequences, _worker_L)
    return _worker_score_fn(motifs, _worker_L)


def make_pool(sequences, L, score_fn_name, n_workers=None):
    # Create a process pool preloaded (via initializer) with the sequences,
    # motif length L and objective. n_workers defaults to all but two CPU cores,
    # leaving headroom for the OS and main process.
    if n_workers is None:
        n_workers = max(1, cpu_count() - 2)
    return Pool(
        processes=n_workers,
        initializer=_pool_init,
        initargs=(sequences, L, score_fn_name),
    )


def score(CS, pool):
    # Score an entire population in parallel. CS (candidate solutions) holds one
    # candidate solution per row; returns a list of scalar fitnesses aligned with CS.
    return pool.map(_score_worker, [CS[i] for i in range(len(CS))])


def score_changed(CS_new, CS_old, SC_old, pool):
    # Incremental re-scoring. After an operator (crossover/mutation) only some
    # candidate solutions actually changed, so re-score just those and reuse the old
    # fitness for the rest. CS_new / CS_old = new / previous candidate solutions;
    # SC_old = scores of the previous population.
    changed_idx = [
        i for i in range(len(CS_new))
        if not np.array_equal(CS_new[i], CS_old[i])  # row differs => needs re-score
    ]

    SC_new = list(SC_old)  # start from a copy of the previous scores

    if not changed_idx:
        return SC_new  # nothing changed: return unmodified copy

    # Only the changed candidate solutions are shipped to workers.
    new_scores = pool.map(_score_worker, [CS_new[i] for i in changed_idx])

    for idx, s in zip(changed_idx, new_scores):
        SC_new[idx] = s  # write fresh fitness back into its original slot
    return SC_new


def Initial(N, sequences, L):
    # Build an initial population of N candidate solutions (N = population size). Each
    # candidate solution holds one random valid start position per sequence: an integer in
    # [0, len(seq) - L] so the length-L window (L = motif length) always fits.
    # Raises if any sequence is shorter than L.
    num_seqs = len(sequences)
    CS = np.zeros([N, num_seqs], dtype=int)  # CS = candidate solutions; rows=candidate solutions, cols=sequences
    for i in range(N):
        for j in range(num_seqs):
            max_start = len(sequences[j]) - L  # last position a window can start at
            if max_start < 0:
                raise ValueError(f"Sequence {j} shorter ({len(sequences[j])}) than L={L}.")
            CS[i, j] = np.random.randint(0, max_start + 1)  # +1: endpoint inclusive
    return CS


def SelectBests(SC, nog):
    # Elitism for a single objective: return the indices of the nog highest-scoring
    # individuals (nog = number of groups, i.e. how many elites to keep). SC = the
    # scores; argsort is ascending, so reverse ([::-1]) to get descending order.
    arr = np.array(SC)
    return list(np.argsort(arr)[::-1][:nog])


def CheckImprovments(CS, SC, BR, BRS):
    # Greedy replacement after an operator: for each individual, keep the variant
    # only if it strictly beats the current one, making crossover/mutation
    # non-worsening per individual. CS = candidate solutions, SC = their scores,
    # BR = the modified (bred) candidate solutions, BRS = BR's scores.
    for i in range(len(CS)):
        if BRS[i] > SC[i]:
            CS[i] = BR[i]   # adopt the improved candidate solution
            SC[i] = BRS[i]  # and its fitness
    return CS, SC
