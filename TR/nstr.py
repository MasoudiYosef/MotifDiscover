import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scoring_functions_and_helpers import (
    read_txt_and_return_lines, Initial,
)
from multi_objective_functions import (
    SCORE_KEYS, make_pool, score_all, score_changed,
    dominates, pareto_front_indices, mo_check_improvements, select_bests_pareto_diverse,
)
from tr import grouping, distributing, IE, retailing, score_name_to_full_string


# Multi-objective Trader run: same distributing/IE/retailing loop as tr.py but scored on all four objectives, kept via Pareto dominance, and written as a Pareto front + per-objective convergence.
def run_nstr(sequences, L, num_runs=1, nob=500, noi=200, nog=20,
                  out_dir='Solutions', n_workers=None):
    os.makedirs(out_dir, exist_ok=True)

    all_pareto_SC = []  # Pareto-front score matrices, one per run
    all_final_SC  = []  # the remaining (dominated) final-population scores, one per run

    # Spin up one worker pool (preloaded with sequences/L) reused for every run.
    with make_pool(sequences, L, n_workers=n_workers) as pool:

        for rn in range(1, num_runs + 1):
            CS = Initial(nob, sequences, L)  # nob random candidate solutions to start this run
            SC = score_all(CS, pool)         # their (N, 4) objective-vector scores
            pareto_maxes = []                 # per-iteration mean score of the Pareto front, for convergence plots

            for i in range(noi):
                bests  = select_bests_pareto_diverse(SC, nog)  # a diverse subset of the current Pareto front (the "leaders")
                GR     = grouping(CS, bests)                   # each candidate solution's assigned leader index
                CS_old = CS.copy()                             # snapshot before this iteration's operators, for score_changed's diffing

                BR = CS.copy()                              # BR = "bred" candidate solutions, mutated by the operator below
                BR = distributing(BR, GR)                   # followers pull start positions from their leader
                BRS = score_changed(BR, CS_old, SC, pool)   # re-score only the rows distributing() actually changed
                CS, SC = mo_check_improvements(CS, SC, BR, BRS)  # keep BR's row only where it Pareto-dominates CS's

                BR = CS.copy()
                BR = IE(BR, GR)                             # leaders exchange start positions with other leaders
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = mo_check_improvements(CS, SC, BR, BRS)

                BR = CS.copy()
                BR = retailing(BR, sequences, L, i, noi)    # every candidate solution gets some positions re-randomized
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = mo_check_improvements(CS, SC, BR, BRS)

                pareto_maxes.append(SC[pareto_front_indices(SC)].mean(axis=0))  # record this iteration's front for convergence

            # Split the final population into Pareto-optimal vs dominated candidate solutions.
            pareto_idx      = pareto_front_indices(SC)
            non_pareto_mask = np.ones(len(SC), dtype=bool)
            non_pareto_mask[pareto_idx] = False
            all_pareto_SC.append(SC[pareto_idx])
            all_final_SC.append(SC[non_pareto_mask])

            # Write the final Pareto front (scores, positions, motifs) to disk.
            with open(f"{out_dir}/Trader_MO_Pareto_{rn}.txt", 'w') as f:
                for idx in pareto_idx:
                    positions  = [int(x) for x in CS[idx]]
                    motifs     = [sequences[j][positions[j]:positions[j]+L]
                                  for j in range(len(sequences))]
                    scores_str = {k: float(SC[idx, ki])
                                  for ki, k in enumerate(SCORE_KEYS)}
                    f.write(f"scores={scores_str}\tpositions={positions}"
                            f"\tmotifs={motifs}\n")

            # Write one convergence file per objective (mean Pareto-front score across iterations).
            arr = np.array(pareto_maxes)
            for ki, sn in enumerate(SCORE_KEYS):
                with open(f"{out_dir}/Trader_MO_{sn}_conv_{rn}.txt", 'w') as f:
                    f.writelines(f"{v}\n" for v in arr[:, ki])

            print(f"Run {rn}/{num_runs} done — Pareto front size: {len(pareto_idx)}")

    return all_pareto_SC, all_final_SC


# Print per-objective min/max/mean across all Pareto-optimal solutions pooled from every run.
def print_pareto_summary(all_pareto_SC):
    pareto_pool = np.vstack(all_pareto_SC)
    print(f"\nTotal Pareto-optimal solutions (across all runs): {len(pareto_pool)}")
    print(f"{'Objective':<28} {'Min':>8} {'Max':>8} {'Mean':>8}")
    print("-" * 56)
    for ki, key in enumerate(SCORE_KEYS):
        col = pareto_pool[:, ki]
        print(f"{score_name_to_full_string(key):<28} "
              f"{col.min():>8.2f} {col.max():>8.2f} {col.mean():>8.2f}")

if __name__ == '__main__':
    FP = '../Datasets/algonu.txt'
    L  = 9

    sequences = read_txt_and_return_lines(FP)
    print(f"Loaded {len(sequences)} sequences, L={L}")

    all_pareto_SC, all_final_SC = run_nstr(
        sequences, L,
        num_runs=50,
        nob=2000,
        noi=10000,
        nog=300,
        out_dir='Solutions',
        n_workers=None,
    )

    print_pareto_summary(all_pareto_SC)