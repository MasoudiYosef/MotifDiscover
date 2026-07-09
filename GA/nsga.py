import os
import sys
import random
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scoring_functions_and_helpers import (
    read_txt_and_return_lines, Initial,
)
from multi_objective_functions import (
    SCORE_KEYS, make_pool, score_all, score_changed,
    dominates, pareto_front_indices, mo_check_improvements, select_bests_pareto_diverse,
)


def Selection(CS, SC, sequences, L, nog):
    r = len(CS)
    bests = select_bests_pareto_diverse(SC, nog)
    saved = [CS[b].copy() for b in bests]
    CS = Initial(r, sequences, L)
    for i, chrom in enumerate(saved):
        CS[i] = chrom
    return CS


def Crossover(CS, COR):
    r, c = len(CS), len(CS[0])
    for _ in range(round(r * COR)):
        r1 = random.randint(0, r - 1)
        r2 = random.randint(0, r - 1)
        p1 = random.randint(0, c - 1)
        p2 = random.randint(0, c - 1)
        if p1 > p2:
            p1, p2 = p2, p1
        temp = CS[r1, p1:p2 + 1].copy()
        CS[r1, p1:p2 + 1] = CS[r2, p1:p2 + 1]
        CS[r2, p1:p2 + 1] = temp
    return CS


def Mutation(CS, sequences, L, MR):
    r, c = len(CS), len(CS[0])
    for _ in range(round(MR * r)):
        inx = random.randint(0, r - 1)
        s   = random.randint(0, c - 1)
        CS[inx, s] = random.randint(0, len(sequences[s]) - L)
    return CS

def run_nsga(sequences, L, num_runs=1, notea=500, noi=100, nog=10,
              MR=0.3, COR=0.3,
              out_dir='Solutions', n_workers=None):
    os.makedirs(out_dir, exist_ok=True)

    all_pareto_SC = []
    all_final_SC  = []

    with make_pool(sequences, L, n_workers=n_workers) as pool:

        for rn in range(1, num_runs + 1):
            CS = Initial(notea, sequences, L)
            SC = score_all(CS, pool)
            pareto_maxes = []

            for i in range(noi):
                CS = Selection(CS, SC, sequences, L, nog)
                SC = score_all(CS, pool)

                CS_old = CS.copy()
                BR  = CS.copy()
                BR  = Crossover(BR, COR)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = mo_check_improvements(CS, SC, BR, BRS)

                CS_old = CS.copy()
                BR  = CS.copy()
                BR  = Mutation(BR, sequences, L, MR)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = mo_check_improvements(CS, SC, BR, BRS)

                pareto_maxes.append(SC[pareto_front_indices(SC)].mean(axis=0))


            pareto_idx      = pareto_front_indices(SC)
            non_pareto_mask = np.ones(len(SC), dtype=bool)
            non_pareto_mask[pareto_idx] = False
            all_pareto_SC.append(SC[pareto_idx])
            all_final_SC.append(SC[non_pareto_mask])

            with open(f"{out_dir}/GA_MO_Pareto_{rn}.txt", 'w') as f:
                for idx in pareto_idx:
                    positions  = [int(x) for x in CS[idx]]
                    motifs     = [sequences[j][positions[j]:positions[j]+L]
                                  for j in range(len(sequences))]
                    scores_str = {k: float(SC[idx, ki])
                                  for ki, k in enumerate(SCORE_KEYS)}
                    f.write(f"scores={scores_str}\tpositions={positions}"
                            f"\tmotifs={motifs}\n")

            arr = np.array(pareto_maxes)
            for ki, sn in enumerate(SCORE_KEYS):
                with open(f"{out_dir}/GA_MO_{sn}_conv_{rn}.txt", 'w') as f:
                    f.writelines(f"{v}\n" for v in arr[:, ki])

            print(f"Run {rn}/{num_runs} done — Pareto front size: {len(pareto_idx)}")

    return all_pareto_SC, all_final_SC

def score_name_to_full_string(score_name):
    return {
        'nuc':      'Identical Nucleotide',
        'nuc_subs':    'Nucleotide Physicochemical',
        'aa':       'Identical AminoAcid',
        'aa_physicochemical': 'AminoAcid Physicochemical',
    }[score_name]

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

    all_pareto_SC, all_final_SC = run_nsga(
        sequences, L,
        num_runs=50,
        notea=2000,
        noi=10000,
        nog=300,
        MR=0.3,
        COR=0.3,
        out_dir='Solutions',
        n_workers=None,
    )

    print_pareto_summary(all_pareto_SC)