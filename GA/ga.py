import os
import random
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scoring_functions_and_helpers import (
    read_txt_and_return_lines, get_motifs,
    score_nuc, score_nuc_subs, score_aa, score_aa_physicochemical,
    SCORE_FUNCS, make_pool, score, score_changed,
    Initial, SelectBests, CheckImprovments,
)


def Selection(CS, SC, sequences, L, nog):
    r = len(CS)
    bests = SelectBests(SC, nog)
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


def run_ga(sequences, L, score_name,
           num_runs=1, notea=500, noi=100, nog=10,
           MR=0.3, COR=0.3,
           out_dir='Solutions', n_workers=None, verbose=True):

    if score_name not in SCORE_FUNCS:
        raise ValueError(f"Unknown scoring scheme: {score_name}. "
                         f"Choose from {list(SCORE_FUNCS)}.")

    if min(len(s) - L for s in sequences) < 0:
        raise ValueError(f"Motif length L={L} exceeds at least one sequence length "
                         f"(shortest = {min(len(s) for s in sequences)}).")

    os.makedirs(out_dir, exist_ok=True)
    num_seqs = len(sequences)

    with make_pool(sequences, L, score_name, n_workers=n_workers) as pool:

        for rn in range(1, num_runs + 1):
            CS = Initial(notea, sequences, L)
            SC = score(CS, pool)

            ham = []

            for i in range(noi):
                CS = Selection(CS, SC, sequences, L, nog)
                SC = score(CS, pool)

                CS_old = CS.copy()
                BR = CS.copy()
                BR = Crossover(BR, COR)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = CheckImprovments(CS, SC, BR, BRS)

                CS_old = CS.copy()
                BR = CS.copy()
                BR = Mutation(BR, sequences, L, MR)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = CheckImprovments(CS, SC, BR, BRS)

                ham.append(max(SC))
                #print(f'Iteration {i}')

            bests = SelectBests(SC, nog)
            best_path = os.path.join(out_dir, f"GA_{score_name}_Bests_{rn}.txt")
            ham_path  = os.path.join(out_dir, f"GA_{score_name}_ham_{rn}.txt")

            with open(best_path, 'w') as f:
                for be in bests:
                    positions = [int(x) for x in CS[be]]
                    motifs = [sequences[j][positions[j]:positions[j] + L]
                              for j in range(num_seqs)]
                    f.write(f"score={SC[be]}\tpositions={positions}\tmotifs={motifs}\n")

            with open(ham_path, 'w') as f:
                for h in ham:
                    f.write(str(h) + '\n')

            if verbose:
                print(f"[{score_name}] run {rn}/{num_runs} finished — "
                      f"best score: {max(SC)}")


def score_name_to_full_string(score_name):
    return {
        'nuc':      'Identical Nucleotide',
        'nuc_subs':    'Nucleotide Physicochemical',
        'aa':       'Identical AminoAcid',
        'aa_physicochemical': 'AminoAcid Physicochemical',
    }[score_name]


if __name__ == "__main__":
    FP = "../Datasets/algonu.txt"
    L  = 9

    sequences = read_txt_and_return_lines(FP)
    print(f"Loaded {len(sequences)} sequences from {FP}")
    print(f"Length stats: min={min(map(len, sequences))}, "
          f"max={max(map(len, sequences))}, L={L}")

    if L % 3 != 0:
        print(f"[warning] L={L} is not a multiple of 3 — "
              f"aa-based scores will use floor(L/3) codons.")

    for score_name in ['nuc', 'nuc_subs', 'aa', 'aa_physicochemical']:
        print(f"\n=== Scoring scheme: {score_name} ===")
        run_ga(
            sequences,
            L=L,
            score_name=score_name,
            num_runs=50,
            notea=2000,
            noi=10000,
            nog=300,
            MR=0.3,
            COR=0.3,
            out_dir='Solutions',
            n_workers=None,
        )