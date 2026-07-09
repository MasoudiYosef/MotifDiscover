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


def grouping(CS):
    GR = []
    for i in range(len(CS)):
        k = random.randint(0, len(CS) // 10)
        GR.append(k)
    return GR


def Attacking(CS, GR, bests, sequence_len):
    r = len(CS)
    for i in range(r):
        if i != GR[i]:
            k = random.randint(1, max(1, int(round(len(CS[0]) * 0.2))))
            for _ in range(k):
                s  = random.randint(0, len(CS[0]) - 1)
                b1 = bests[random.randint(0, len(bests) - 1)]
                CS[i, s] = CS[b1, s]
    return CS


def Crossing(CS, GR, max_starts):
    c = len(CS[0])
    r = len(CS)
    for i in range(r):
        if i != GR[i]:
            a = random.randint(0, c - 1)
            b = random.randint(0, c - 1)
            if a > b:
                a, b = b, a
            for j in range(a, b + 1):
                CS[i, j] = random.randint(0, max_starts[j])
    return CS


def Passing(CS, max_starts):
    c = len(CS[0])
    r = len(CS)
    for i in range(r):
        a = random.randint(0, c - 1)
        b = random.randint(0, c - 1)
        CS[i, a], CS[i, b] = CS[i, b], CS[i, a]
        CS[i, a] = min(CS[i, a], max_starts[a])
        CS[i, b] = min(CS[i, b], max_starts[b])
    return CS

def run_wcc(sequences, L, score_name,
            num_runs=1, notea=500, noi=100, nog=10,
            out_dir='Solutions', verbose=True, n_workers=None):

    if score_name not in SCORE_FUNCS:
        raise ValueError(f"Unknown scoring scheme: {score_name}. "
                         f"Choose from {list(SCORE_FUNCS)}.")
    os.makedirs(out_dir, exist_ok=True)

    num_seqs   = len(sequences)
    seq_len    = len(sequences[0])
    max_starts = [len(s) - L for s in sequences]
    if min(max_starts) < 0:
        raise ValueError(f"Motif length L={L} exceeds at least one sequence length "
                         f"(shortest = {min(len(s) for s in sequences)}).")

    with make_pool(sequences, L, score_name, n_workers=n_workers) as pool:

        for rn in range(1, num_runs + 1):
            CS = Initial(notea, sequences, L)
            SC = score(CS, pool)

            ham = []

            for i in range(noi):
                bests  = SelectBests(SC, nog)
                GR     = grouping(CS)
                CS_old = CS.copy()

                BR  = CS.copy()
                BR  = Attacking(BR, GR, bests, seq_len)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = CheckImprovments(CS, SC, BR, BRS)

                BR  = CS.copy()
                BR  = Crossing(BR, GR, max_starts)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = CheckImprovments(CS, SC, BR, BRS)

                BR  = CS.copy()
                BR  = Passing(BR, max_starts)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = CheckImprovments(CS, SC, BR, BRS)

                ham.append(max(SC))

            bests     = SelectBests(SC, nog)
            best_path = os.path.join(out_dir, f"WCC_{score_name}_Bests_{rn}.txt")
            ham_path  = os.path.join(out_dir, f"WCC_{score_name}_ham_{rn}.txt")

            with open(best_path, 'w') as f:
                for be in bests:
                    positions = [int(x) for x in CS[be]]
                    motifs    = [sequences[j][positions[j]:positions[j] + L]
                                 for j in range(num_seqs)]
                    f.write(f"score={SC[be]}\tpositions={positions}\tmotifs={motifs}\n")

            with open(ham_path, 'w') as f:
                for h in ham:
                    f.write(str(h) + '\n')

            if verbose:
                print(f"[{score_name}] run {rn}/{num_runs} finished — "
                      f"best score: {max(SC):.4f}")


def score_name_to_full_string(score_name):
    return {
        'nuc':      'N-based Identity',
        'nuc_subs':    'N-based Substitution',
        'aa':       'AA-based Identity',
        'aa_physicochemical': 'AA-based Substitution',
    }[score_name]


if __name__ == "__main__":
    FP = "../Datasets/algonu.txt"
    L  = 9

    sequences = read_txt_and_return_lines(FP)
    print(f"Loaded {len(sequences)} sequences from {FP}")
    print(f"Length stats: min={min(map(len, sequences))}, "
          f"max={max(map(len, sequences))}, L={L}")

    for score_name in ['nuc', 'nuc_subs', 'aa', 'aa_physicochemical']:
        print(f"\n=== Scoring scheme: {score_name} ===")
        run_wcc(
            sequences,
            L=L,
            score_name=score_name,
            num_runs=50,
            notea=2000,
            noi=10000,
            nog=300,
            out_dir='Solutions',
            n_workers=None,
        )