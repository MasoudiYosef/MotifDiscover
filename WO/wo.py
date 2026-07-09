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

def clamp_positions(CS, seq_lengths, L):
    r, c = CS.shape
    for i in range(r):
        for j in range(c):
            max_start = seq_lengths[j] - L
            if CS[i, j] < 0 or CS[i, j] > max_start:
                CS[i, j] = random.randint(0, max_start)
    return CS


def MoToBe(CS, bests):
    r, c = CS.shape
    for i in range(r):
        if i != bests[0]:
            k = random.randint(1, max(1, int(round(c * 0.2))))
            for _ in range(k):
                s = random.randint(0, c - 1)
                CS[i, s] = CS[bests[0], s]
    return CS


def CirMo(CS, bests):
    r, c = CS.shape
    for i in range(r):
        if i != bests[0]:
            k = random.randint(1, max(1, int(round(c * 0.2))))
            for _ in range(k):
                s  = random.randint(0, c - 1)
                rr = random.randint(0, c - 1)
                CS[i, s], CS[i, rr] = CS[i, rr], CS[i, s]
    return CS


def RanSe(CS, bests, seq_lengths, L):
    r, c = CS.shape
    for i in range(r):
        if i != bests[0]:
            for _ in range(2):
                s = random.randint(0, c - 1)
                max_start = seq_lengths[s] - L
                CS[i, s] = random.randint(0, max_start)
    return CS

def run_woa(sequences, L, score_fn_name,
            nob=100, noi=100, nog=1,
            num_runs=1, out_dir='Solutions',
            n_workers=None):

    os.makedirs(out_dir, exist_ok=True)
    seq_lengths  = [len(s) for s in sequences]
    best_scores  = []
    all_hams     = []

    for rn in range(1, num_runs + 1):
        with make_pool(sequences, L, score_fn_name, n_workers=n_workers) as pool:

            CS  = Initial(nob, sequences, L)
            SC  = score(CS, pool)
            ham = []

            for i in range(noi):
                bests  = SelectBests(SC, nog)
                CS_old = CS.copy()

                BR  = CS.copy()
                BR  = MoToBe(BR, bests)
                BR  = clamp_positions(BR, seq_lengths, L)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = CheckImprovments(CS, SC, BR, BRS)

                BR  = CS.copy()
                BR  = CirMo(BR, bests)
                BR  = clamp_positions(BR, seq_lengths, L)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = CheckImprovments(CS, SC, BR, BRS)

                BR  = CS.copy()
                BR  = RanSe(BR, bests, seq_lengths, L)
                BRS = score_changed(BR, CS_old, SC, pool)
                CS, SC = CheckImprovments(CS, SC, BR, BRS)

                ham.append(max(SC))


        NOG_OUT   = 10
        top_bests = SelectBests(SC, NOG_OUT)

        with open(f"{out_dir}/WOA_{score_fn_name}_ham_{rn}.txt", 'w') as f:
            f.writelines(f"{h}\n" for h in ham)
        with open(f"{out_dir}/WOA_{score_fn_name}_Bests_{rn}.txt", 'w') as f:
            for be in top_bests:
                positions = list(map(int, CS[be]))
                motifs    = get_motifs(CS[be], sequences, L)
                f.write(f"score={SC[be]}\tpositions={positions}\tmotifs={motifs}\n")

        best_scores.append(max(SC))
        all_hams.append(ham)
        print(f"  [WOA/{score_fn_name}] run {rn}/{num_runs} — best={max(SC)}")

    return best_scores, all_hams

def score_name_to_full_string(score_name):
    return {
        'nuc':      'Identical Nucleotide',
        'nuc_subs':    'Nucleotide Physicochemical',
        'aa':       'Identical AminoAcid',
        'aa_physicochemical': 'AminoAcid Physicochemical',
    }[score_name]

if __name__ == "__main__":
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

    out_dir = 'Solutions'
    nob = 2000
    noi = 10000
    nog = 1

    scoring_methods = ['nuc', 'nuc_subs', 'aa', 'aa_physicochemical']

    for tag in scoring_methods:
        print(f"\n==== WOA — scoring: {tag} ====")

        best_scores, all_hams = run_woa(
            sequences, L,
            score_fn_name=tag,
            nob=nob,
            noi=noi,
            nog=nog,
            num_runs=NUM_RUNS,
            out_dir=out_dir,
            n_workers=None,   # None = cpu_count() - 2
        )