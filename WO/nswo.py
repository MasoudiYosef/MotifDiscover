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
from wo import MoToBe, CirMo, RanSe, clamp_positions, score_name_to_full_string

def run_nswo(sequences, L, num_runs=1, nob=500, noi=350,
               out_dir='Solutions', n_workers=None):

    os.makedirs(out_dir, exist_ok=True)
    seq_lengths = [len(s) for s in sequences]

    all_pareto_SC = []
    all_final_SC  = []

    with make_pool(sequences, L, n_workers=n_workers) as pool:

        for rn in range(1, num_runs + 1):
            CS = Initial(nob, sequences, L)
            SC = score_all(CS, pool)
            pareto_maxes = []

            for i in range(noi):
                bests  = select_bests_pareto_diverse(SC, 1)
                CS_old = CS.copy()

                BR  = CS.copy()
                BR  = MoToBe(BR, bests)
                BR  = clamp_positions(BR, seq_lengths, L)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = mo_check_improvements(CS, SC, BR, BRS)

                BR  = CS.copy()
                BR  = CirMo(BR, bests)
                BR  = clamp_positions(BR, seq_lengths, L)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = mo_check_improvements(CS, SC, BR, BRS)

                BR  = CS.copy()
                BR  = RanSe(BR, bests, seq_lengths, L)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = mo_check_improvements(CS, SC, BR, BRS)
                pareto_maxes.append(SC[pareto_front_indices(SC)].mean(axis=0))

            pareto_idx      = pareto_front_indices(SC)
            non_pareto_mask = np.ones(len(SC), dtype=bool)
            non_pareto_mask[pareto_idx] = False
            all_pareto_SC.append(SC[pareto_idx])
            all_final_SC.append(SC[non_pareto_mask])

            with open(f"{out_dir}/WOA_MO_Pareto_{rn}.txt", 'w') as f:
                for idx in pareto_idx:
                    positions  = [int(x) for x in CS[idx]]
                    motifs     = [sequences[j][positions[j]:positions[j]+L]
                                  for j in range(len(sequences))]
                    scores_str = {k: float(SC[idx, ki])
                                  for ki, k in enumerate(SCORE_KEYS)}
                    f.write(f"scores={scores_str}\tpositions={positions}\t"
                            f"motifs={motifs}\n")

            arr = np.array(pareto_maxes)
            for ki, sn in enumerate(SCORE_KEYS):
                with open(f"{out_dir}/WOA_MO_{sn}_conv_{rn}.txt", 'w') as f:
                    f.writelines(f"{v}\n" for v in arr[:, ki])

            print(f"Run {rn}/{num_runs} — Pareto front size: {len(pareto_idx)}")

    return all_pareto_SC, all_final_SC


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

    all_pareto_SC, all_final_SC = run_nswo(
        sequences, L,
        num_runs=50,
        nob=2000,
        noi=10000,
        out_dir='Solutions',
        n_workers=None,   # None = cpu_count() - 2
    )

    print_pareto_summary(all_pareto_SC)