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


def Move(CS, bests, A):
    c = len(CS[0])
    r = len(CS)
    bests_set = set(bests)
    for i in range(r):
        if i not in bests_set:
            for _ in range(A):
                for b in bests:
                    s = random.randint(0, c - 1)
                    CS[i, s] = CS[b, s]
    return CS


def SecondMove(CS, bests, A, sequences, L):
    c = len(CS[0])
    r = len(CS)
    bests_set = set(bests)
    for i in range(r):
        if i not in bests_set:
            for _ in range(A):
                s = random.randint(0, c - 1)
                max_pos = len(sequences[s]) - L
                CS[i, s] = random.randint(0, max_pos)
    return CS

def run_wolf(sequences, L, score_fn_name,
             now=100, noi=100, nob=3, A_init=2, nog=10,
             n_workers=None, out_dir='Solutions', tag='nuc', rn=1):

    with make_pool(sequences, L, score_fn_name, n_workers=n_workers) as pool:

        CS = Initial(now, sequences, L)
        SC = score(CS, pool)

        A   = A_init
        ham = []

        for i in range(noi):
            if i > noi / 2:
                A = 1

            bests  = SelectBests(SC, nob)
            CS_old = CS.copy()

            BR  = CS.copy()
            BR  = Move(BR, bests, A)
            BRS = score_changed(BR, CS_old, SC, pool)
            CS, SC = CheckImprovments(CS, SC, BR, BRS)

            BR  = CS.copy()
            BR  = SecondMove(BR, bests, A, sequences, L)
            BRS = score_changed(BR, CS_old, SC, pool)
            CS, SC = CheckImprovments(CS, SC, BR, BRS)

            ham.append(max(SC))
            #print(f'Iteration {i}')

            if (i + 1) % 25 == 0:
                print(f"  [{score_fn_name}] iter {i+1}/{noi} — best: {max(SC):.4f}")

    final_bests = SelectBests(SC, nog)

    os.makedirs(out_dir, exist_ok=True)
    with open(f'{out_dir}/Wolf_Bests_{tag}_{rn}.txt', 'w') as F:
        for be in final_bests:
            positions = CS[be].tolist()
            motifs    = get_motifs(CS[be], sequences, L)
            F.write(f'{positions}\t{motifs}\tscore={SC[be]}\n')

    with open(f'{out_dir}/Wolf_ham_{tag}_{rn}.txt', 'w') as F:
        for h in ham:
            F.write(str(h) + '\n')

    return ham, final_bests, CS, SC

def score_name_to_full_string(score_name):
    return {
        'nuc':      'Identical Nucleotide',
        'nuc_subs':    'Nucleotide Physicochemical',
        'aa':       'Identical AminoAcid',
        'aa_physicochemical': 'AminoAcid Physicochemical',
    }[score_name]


if __name__ == '__main__':
    FP       = "../Datasets/algonu.txt"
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

    scoring_methods = [
        'nuc',
        'nuc_subs',
        'aa',
        'aa_physicochemical',
    ]

    for tag in scoring_methods:
        print(f"\n==== Wolf — scoring: {tag} ====")

        for rn in range(1, NUM_RUNS + 1):
            ham, final_bests, CS, SC = run_wolf(
                sequences, L,
                score_fn_name=tag,
                now=2000,
                noi=10000,
                nob=3,
                A_init=2,
                nog=300,
                n_workers=None,   # None = cpu_count() - 2
                out_dir='Solutions',
                tag=tag,
                rn=rn,
            )
            print(f"  run {rn:2d}/{NUM_RUNS} finished — best score = {max(ham):.4f}")