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
from gw import Move, SecondMove, score_name_to_full_string

def run_nsgw(sequences, L, num_runs=1, now=1000, noi=350,
                nob=3, A_init=2, nog=20, n_workers=None, out_dir='Solutions'):
    os.makedirs(out_dir, exist_ok=True)

    all_pareto_SC = []
    all_final_SC  = []

    with make_pool(sequences, L, n_workers=n_workers) as pool:

        for rn in range(1, num_runs + 1):
            CS = Initial(now, sequences, L)
            SC = score_all(CS, pool)
            A  = A_init
            pareto_maxes = []

            for i in range(noi):
                if i > noi / 2:
                    A = 1

                bests  = select_bests_pareto_diverse(SC, nob)
                CS_old = CS.copy()

                BR  = CS.copy()
                BR  = Move(BR, bests, A)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = mo_check_improvements(CS, SC, BR, BRS)

                BR  = CS.copy()
                BR  = SecondMove(BR, bests, A, sequences, L)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = mo_check_improvements(CS, SC, BR, BRS)
                #print(f'Iteration {i}')
                pareto_maxes.append(SC[pareto_front_indices(SC)].mean(axis=0))


            pareto_idx      = pareto_front_indices(SC)
            non_pareto_mask = np.ones(len(SC), dtype=bool)
            non_pareto_mask[pareto_idx] = False
            all_pareto_SC.append(SC[pareto_idx])
            all_final_SC.append(SC[non_pareto_mask])

            with open(f"{out_dir}/Wolf_MO_Pareto_{rn}.txt", 'w') as f:
                for idx in pareto_idx:
                    positions  = [int(x) for x in CS[idx]]
                    motifs     = [sequences[j][positions[j]:positions[j] + L]
                                  for j in range(len(sequences))]
                    scores_str = {k: float(SC[idx, ki])
                                  for ki, k in enumerate(SCORE_KEYS)}
                    f.write(f"scores={scores_str}\t"
                            f"positions={positions}\t"
                            f"motifs={motifs}\n")

            arr = np.array(pareto_maxes)
            for ki, sn in enumerate(SCORE_KEYS):
                with open(f"{out_dir}/Wolf_MO_{sn}_conv_{rn}.txt", 'w') as f:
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
    FP = "../Datasets/algonu.txt"
    L  = 9

    sequences = read_txt_and_return_lines(FP)
    num_seqs  = len(sequences)
    print(f"Loaded {num_seqs} sequences, L={L}")

    if L % 3 != 0:
        print(f"[warning] L={L} is not a multiple of 3 — "
              f"aa-based scores will use floor(L/3) codons.")

    all_pareto_SC, all_final_SC = run_nsgw(
        sequences, L,
        num_runs=50,
        now=2000,
        noi=10000,
        nob=3,
        A_init=2,
        nog=300,
        n_workers=None,   # None = cpu_count() - 2
        out_dir='Solutions',
    )

    print_pareto_summary(all_pareto_SC)