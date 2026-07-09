import numpy as np
from multiprocessing import Pool, cpu_count

from scoring_functions_and_helpers import get_motifs, SCORE_FUNCS

# The four objectives evaluated together for every candidate solution. Their order fixes
# the column layout of the score matrix produced by score_all(): column 0 = nuc
# (identical-nucleotide consensus), 1 = nuc_subs (nucleotide similarity),
# 2 = aa (identical amino acid), 3 = aa_physicochemical (BLOSUM62 similarity).
SCORE_KEYS = ['nuc', 'nuc_subs', 'aa', 'aa_physicochemical']

# --- Parallel-scoring scaffolding -------------------------------------------
# Each worker process caches the read-only inputs in these module-level globals,
# set once when the pool starts, so they are not re-pickled with every task.
# Every worker here evaluates all four objectives at once (there is no single
# chosen scoring function). L = motif length.
_worker_sequences = None
_worker_L         = None


def _pool_init(sequences, L):
    # Pool initializer: stash the shared, read-only data in each worker's globals.
    # L = motif length.
    global _worker_sequences, _worker_L
    _worker_sequences = sequences
    _worker_L         = L


def _score_all_worker(chromosome):
    # Score one candidate solution (a vector of start positions) on all four objectives
    # at once, returning a length-4 vector in SCORE_KEYS order. Motifs are
    # extracted once and reused across the objectives.
    motifs = get_motifs(chromosome, _worker_sequences, _worker_L)
    return np.array([SCORE_FUNCS[key](motifs, _worker_L) for key in SCORE_KEYS])


def make_pool(sequences, L, n_workers=None):
    # Create a process pool preloaded with the sequences and motif length L.
    # n_workers defaults to all but two CPU cores, leaving headroom for the OS
    # and main process.
    if n_workers is None:
        n_workers = max(1, cpu_count() - 2)
    return Pool(
        processes=n_workers,
        initializer=_pool_init,
        initargs=(sequences, L),
    )


def score_all(CS, pool):
    # Evaluate the whole population in parallel. CS (candidate solutions) holds one
    # candidate solution per row; each worker returns a length-4 objective vector, and
    # vstack packs them into an (N, 4) matrix (rows = individuals, cols = the four
    # objectives; N = population size).
    results = pool.map(_score_all_worker, [CS[i] for i in range(len(CS))])
    return np.vstack(results)


def score_changed(CS_new, CS_old, SC_old, pool):
    # Incremental re-scoring: re-evaluate only the candidate solutions an operator actually
    # changed and reuse cached objective vectors for the rest. CS_new / CS_old =
    # new / previous candidate solutions; SC_old = the previous (N, 4) score matrix.
    changed_idx = [
        i for i in range(len(CS_new))
        if not np.array_equal(CS_new[i], CS_old[i])  # row differs => needs re-score
    ]

    SC_new = SC_old.copy()  # start from a copy of the previous score matrix

    if not changed_idx:
        return SC_new  # nothing changed

    # Only the changed candidate solutions go to the workers.
    new_scores = pool.map(_score_all_worker, [CS_new[i] for i in changed_idx])

    for idx, scores in zip(changed_idx, new_scores):
        SC_new[idx] = scores  # write the fresh objective vector back into place
    return SC_new


def dominates(a, b):
    # Pareto dominance for maximisation: a dominates b when a is at least as good
    # on every objective AND strictly better on at least one. a and b are length-4
    # objective vectors. When a dominates b, a is unambiguously the better solution.
    return bool(np.all(a >= b) and np.any(a > b))


def pareto_front_indices(SC):
    # Return the indices of the non-dominated (Pareto-optimal) rows of the (N, 4)
    # score matrix SC -- the solutions that no other solution beats on all
    # objectives at once. Computed with a vectorised all-pairs comparison:
    #   SC[:, None, :] has shape (N, 1, 4); SC[None, :, :] has shape (1, N, 4);
    # broadcasting compares every individual i against every individual j.
    all_geq = np.all(SC[:, None, :] >= SC[None, :, :], axis=2)  # i >= j on all objectives
    any_gt  = np.any(SC[:, None, :] >  SC[None, :, :], axis=2)  # i >  j on some objective
    dominates_mat = all_geq & any_gt          # entry [i, j] True => i dominates j
    np.fill_diagonal(dominates_mat, False)    # an individual never dominates itself
    is_dominated = np.any(dominates_mat, axis=0)  # is column j dominated by any i?
    return np.where(~is_dominated)[0]         # keep individuals nobody dominates


def mo_check_improvements(CS, SC, BR, BRS):
    # Greedy replacement after an operator, in the Pareto sense. For each
    # individual, replace it with the operator-produced variant only when that
    # variant dominates the current solution (better on all objectives, strictly
    # better on one). CS = candidate solutions, SC = their (N, 4) scores, BR = the
    # modified (bred) candidate solutions, BRS = BR's scores.
    for i in range(len(CS)):
        if dominates(BRS[i], SC[i]):
            CS[i] = BR[i].copy()
            SC[i] = BRS[i].copy()
    return CS, SC


def select_bests_pareto_diverse(SC, nog):
    # Choose nog "elite" individuals (nog = number of groups) favouring the Pareto
    # front while keeping them spread out in objective space, so the selection does
    # not collapse onto one corner of the front. SC = the (N, 4) score matrix.
    pareto_idx = pareto_front_indices(SC)
    if len(pareto_idx) == 0:
        pareto_idx = np.arange(len(SC))  # degenerate fallback: treat all as front

    if len(pareto_idx) <= nog:
        # Front is small: take all of it, then top up with randomly chosen
        # non-front individuals until nog are selected.
        others = [i for i in range(len(SC)) if i not in set(pareto_idx)]
        needed = nog - len(pareto_idx)
        extra = list(np.random.choice(others, min(needed, len(others)), replace=False))
        return list(pareto_idx) + extra

    # Front is larger than nog: pick a diverse subset via farthest-point sampling.
    selected = [pareto_idx[0]]  # seed with the first front member
    while len(selected) < nog:
        remaining = [i for i in pareto_idx if i not in selected]
        # For each candidate, compute its distance to the nearest already-selected
        # point, then greedily add the candidate that is farthest from the current
        # set (maximising spread across the 4-dimensional objective space).
        distances = np.min([np.linalg.norm(SC[remaining] - SC[s], axis=1) for s in selected], axis=0)
        best_candidate = remaining[np.argmax(distances)]
        selected.append(best_candidate)
    return selected
