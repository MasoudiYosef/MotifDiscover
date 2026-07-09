import random
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scoring_functions_and_helpers import (
    read_txt_and_return_lines, get_motifs,
    score_nuc, score_nuc_subs, score_aa, score_aa_physicochemical,
    SCORE_FUNCS, make_pool, score, score_changed,
    Initial, SelectBests, CheckImprovments,
)


# Assign each candidate solution a random elite ("leader") index from bests; an elite can draw itself.
def grouping(CS, bests):
    return [bests[random.randint(0, len(bests) - 1)] for _ in range(len(CS))]


# Non-leader candidate solutions copy a chunk of start positions from their assigned leader's candidate solution.
def distributing(CS, GR):
    c    = len(CS[0])
    r    = len(CS)
    for i in range(r):
        if i != GR[i]:
            k = random.randint(1, int(round(c * 0.20)))
            for _ in range(k):
                s = random.randint(0, c - 1)
                CS[i, s] = CS[GR[i], s]
    return CS


# Information exchange: leader candidate solutions copy start positions from another randomly chosen leader.
def IE(CS, GR):
    c    = len(CS[0])
    r    = len(CS)
    for i in range(r):
        if i == GR[i]:
            k = random.randint(1, int(round(c * 0.20)))
            for _ in range(k):
                s  = random.randint(0, c - 1)
                rr = random.randint(0, len(GR) - 1)
                CS[i, s] = CS[GR[rr], s]
    return CS


# Every candidate solution gets some start positions re-randomized; the fraction shrinks linearly as itr -> noi.
def retailing(CS, sequences, L, itr, noi):
    c = len(CS[0])
    r = len(CS)
    for i in range(r):
        k = max(1, int(round(c * (1 - itr / noi))))
        for _ in range(k):
            s         = random.randint(0, c - 1)
            max_start = len(sequences[s]) - L
            CS[i, s]  = random.randint(0, max_start)
    return CS


# Single-objective Trader run: init population, iterate distributing/IE/retailing with greedy accept, write best + convergence history to disk.
def run_trader(sequences, L, score_fn_name,
               nob=1000, noi=100, nog=10,
               n_workers=None, out_dir='Solutions', tag=None, rn=1):

    if tag is None:
        tag = score_fn_name  # default the output-file tag to the scoring scheme's name

    # Spin up one worker pool (preloaded with sequences/L/score_fn_name) reused for the whole run.
    with make_pool(sequences, L, score_fn_name, n_workers=n_workers) as pool:

        CS = Initial(nob, sequences, L)  # nob random candidate solutions to start
        SC = score(CS, pool)             # their initial scores

        ham = []  # best score per iteration, i.e. the convergence history

        for i in range(noi):
            bests  = SelectBests(SC, nog)     # indices of the nog highest-scoring candidate solutions (the "leaders")
            GR     = grouping(CS, bests)      # each candidate solution's assigned leader index
            CS_old = CS.copy()                # snapshot before this iteration's operators, for score_changed's diffing


            BR  = CS.copy()                       # BR = "bred" candidate solutions, mutated by the operator below
            BR  = distributing(BR, GR)            # followers pull start positions from their leader
            BRS = score_changed(BR, CS_old, SC, pool)  # re-score only the rows distributing() actually changed
            CS, SC = CheckImprovments(CS, SC, BR, BRS) # keep BR's row only where it strictly improved on CS's

            BR  = CS.copy()
            BR  = IE(BR, GR)                           # leaders exchange start positions with other leaders
            BRS = score_changed(BR, CS_old, SC, pool)
            CS, SC = CheckImprovments(CS, SC, BR, BRS)

            BR  = CS.copy()
            BR  = retailing(BR, sequences, L, i, noi)  # every candidate solution gets some positions re-randomized
            BRS = score_changed(BR, CS_old, SC, pool)
            CS, SC = CheckImprovments(CS, SC, BR, BRS)

            ham.append(max(SC))  # record this iteration's best score for the convergence curve

    # After the pool closes, pick the single best candidate solution found across all iterations.
    best_idx       = SC.index(max(SC))
    best_positions = CS[best_idx].tolist()               # its start position per sequence
    best_motifs    = get_motifs(CS[best_idx], sequences, L)  # the length-L windows those positions cut out
    best_score     = max(SC)

    os.makedirs(out_dir, exist_ok=True)
    # Write the single best candidate solution (score, positions, motifs) to disk.
    with open(f"{out_dir}/Trader_Bests_{tag}_{rn}.txt", "w") as f:
        f.write(f"score={best_score}\t"
                f"positions={list(map(int, best_positions))}\t"
                f"motifs={best_motifs}\n")

    # Write the per-iteration best-score history (for plotting convergence) to disk.
    with open(f"{out_dir}/Trader_ham_{tag}_{rn}.txt", "w") as f:
        for h in ham:
            f.write(str(h) + "\n")

    return ham, best_positions, best_motifs, best_score

# Map a scoring-scheme key to its human-readable label for printing.
def score_name_to_full_string(score_name):
    return {
        'nuc':      'Identical Nucleotide',
        'nuc_subs':    'Nucleotide Physicochemical',
        'aa':       'Identical AminoAcid',
        'aa_physicochemical': 'AminoAcid Physicochemical',
    }[score_name]


if __name__ == '__main__':
    FP       = '../Datasets/algonu.txt'
    L        = 9
    NUM_RUNS = 50

    sequences   = read_txt_and_return_lines(FP)
    num_seqs    = len(sequences)
    seq_lengths = [len(s) for s in sequences]
    print(f"Loaded {num_seqs} sequences "
          f"(lengths {min(seq_lengths)}..{max(seq_lengths)}), motif length L={L}")

    if L % 3 != 0:
        print(f"[warning] L={L} is not a multiple of 3 — "
              f"aa-based scores will use floor(L/3) codons.")

    out_dir = 'Solutions'
    nob = 2000
    noi = 10000
    nog = 300

    scoring_methods = ['nuc', 'nuc_subs', 'aa', 'aa_physicochemical']

    for tag in scoring_methods:
        print(f"\n==== Trader — scoring: {tag} ====")

        for rn in range(1, NUM_RUNS + 1):
            ham, best_positions, best_motifs, best_score = run_trader(
                sequences, L,
                score_fn_name=tag,
                nob=nob,
                noi=noi,
                nog=nog,
                n_workers=None,
                out_dir=out_dir,
                tag=tag,
                rn=rn,
            )

            print(f"  run {rn:2d}/{NUM_RUNS} finished — best score = {best_score:.4f}")