import sys
import math
import numpy as np
import matplotlib.pyplot as plt
from Bio import SeqIO
from Bio import Align
from collections import Counter, defaultdict

# The 20 standard amino acids (in BLOSUM order for consistency)
AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
ALPHABET = list(AMINO_ACIDS)
PSEUDOCOUNT = 0.0001 # A small pseudocount is used for frequency smoothing

def calculate_iid_background(sequences):
    """
    Calculates the I.I.D. (Independent and Identically Distributed) background
    frequencies from the database sequences.
    """
    total_counts = Counter()
    total_length = 0

    for seq_record in sequences:
        # Filter sequence to only include standard amino acids
        seq = str(seq_record.seq).upper()
        clean_seq = "".join(r for r in seq if r in ALPHABET)
        
        total_counts.update(clean_seq)
        total_length += len(clean_seq)

    # Calculate frequencies (probabilities) with pseudocounts
    iid_freq = {aa: (total_counts.get(aa, 0) + PSEUDOCOUNT) / (total_length + len(ALPHABET) * PSEUDOCOUNT)
                for aa in ALPHABET}
    
    return iid_freq


def calculate_mc_background(sequences):
    """
    Calculates the Markov Chain (MC) background model: 
    initial residue frequencies and transition probabilities.
    """
    
    initial_counts = Counter()
    # Initialize transition counts with pseudocounts
    transition_counts = defaultdict(lambda: Counter({aa: PSEUDOCOUNT for aa in ALPHABET}))
    
    for seq_record in sequences:
        # Filter sequence
        seq = str(seq_record.seq).upper()
        clean_seq = "".join(r for r in seq if r in ALPHABET)

        if not clean_seq:
            continue

        # Count initial residue
        initial_counts.update(clean_seq[0])

        # Count transitions
        for i in range(len(clean_seq) - 1):
            res1 = clean_seq[i]
            res2 = clean_seq[i+1]
            transition_counts[res1][res2] += 1
            
    # Add pseudocount for initial counts and normalize
    initial_total = sum(initial_counts.values()) + len(ALPHABET) * PSEUDOCOUNT
    initial_freq = {aa: (initial_counts.get(aa, 0) + PSEUDOCOUNT) / initial_total
                    for aa in ALPHABET}

    # Normalize transition counts to get probabilities
    transition_probabilities = {
        res1: {
            res2: (count) / (sum(transition_counts[res1].values()))
            for res2, count in transition_counts[res1].items()
        } for res1 in ALPHABET
    }

    return {'initial': initial_freq, 'transition': transition_probabilities}


def log_odds_score(seq1, seq2, aligner, background_model, iid=True):
    """
    Calculates the background-corrected log-odds score.
    Score = Alignment_Score - (Log2 P_B(seq1) + Log2 P_B(seq2))
    """
    
    # Clean sequences
    s1 = "".join(r for r in str(seq1.seq).upper() if r in ALPHABET)
    s2 = "".join(r for r in str(seq2.seq).upper() if r in ALPHABET)
    
    if not s1 or not s2:
        return 0.0

    # 1. Calculate Alignment Score (Foreground)
    # The aligner object is passed directly from main
    alignment_score = aligner.score(s1, s2)
    
    # 2. Calculate Log-Likelihood of each sequence under the Background Model (Log2 P_B(seq))
    def sequence_log_likelihood(sequence, model, iid_model):
        log_prob = 0.0
        
        if iid_model:
            iid_freq = model
            for residue in sequence:
                # Use math.log2 for log-odds base 2
                log_prob += math.log2(iid_freq.get(residue, PSEUDOCOUNT))
        else: # Markov Chain Model
            initial_freq = model['initial']
            transition_prob = model['transition']
            
            # Initial residue probability
            log_prob += math.log2(initial_freq.get(sequence[0], PSEUDOCOUNT))
            
            # Transition probabilities
            for i in range(len(sequence) - 1):
                res1 = sequence[i]
                res2 = sequence[i+1]
                # Use .get() for safety, though pseudocounts should cover all AAs
                log_prob += math.log2(transition_prob.get(res1, {}).get(res2, PSEUDOCOUNT))
                
        return log_prob

    log_likelihood_s1 = sequence_log_likelihood(s1, background_model, iid)
    log_likelihood_s2 = sequence_log_likelihood(s2, background_model, iid)
    
    # 3. Calculate Background Corrected Log-Odds Score
    corrected_score = alignment_score - (log_likelihood_s1 + log_likelihood_s2)
    
    return corrected_score


def load_data(database_file, query_file):
    """
    Loads sequences from FASTA files.
    NOTE: Assumes plain FASTA files 'database.fasta' and 'query.fasta' based on file upload.
    If gzipped, adjust the database loading block.
    """
    queries = list(SeqIO.parse(query_file, "fasta"))
    database = list(SeqIO.parse(database_file, 'fasta'))
    
    return database, queries


def plot_scores(iid_scores, mc_scores):
    """
    Plots the histogram of the background-corrected log-odds scores.
    """
    plt.figure(figsize=(10, 6))
    
    plt.hist(iid_scores, bins=50, alpha=0.6, label='I.I.D. Background Model', color='blue')
    plt.hist(mc_scores, bins=50, alpha=0.6, label='Markov Chain Background Model', color='red')
    
    plt.title('Distribution of Background-Corrected Log-Odds Scores')
    plt.xlabel('Log-Odds Score')
    plt.ylabel('Frequency')
    plt.legend(loc='upper right')
    plt.grid(axis='y', alpha=0.5)
    
    # Save the plot for inclusion in the PDF
    plt.savefig("log_odds_score_distribution.png")
    
    
def main(database_file, query_file):
    # Load sequences
    database, queries = load_data(database_file, query_file)
    
    # Calculate background models
    iid_background = calculate_iid_background(database)
    mc_background = calculate_mc_background(database)
    
    # Initialize the aligner (Part a)
    aligner = Align.PairwiseAligner(
        mode = "local",
        open_gap_score = -11.0,
        extend_gap_score = -3,
        substitution_matrix = Align.substitution_matrices.load("BLOSUM62")
    )

    # Perform pairwise alignments and compute log-odds scores (Part b)
    iid_scores = []
    mc_scores = []
    
    # Align and score all pairs
    for query_seq in queries:
        for db_seq in database:
            score_iid = log_odds_score(query_seq, db_seq, aligner, iid_background, iid=True)
            iid_scores.append(score_iid)
            
            score_mc = log_odds_score(query_seq, db_seq, aligner, mc_background, iid=False)
            mc_scores.append(score_mc)
            
    # Plot the scores (Part c)
    plot_scores(iid_scores, mc_scores)
    
    # Print statistics for manual analysis
    print(f"IID Scores (Mean/StdDev): {np.mean(iid_scores):.2f} / {np.std(iid_scores):.2f}")
    print(f"MC Scores (Mean/StdDev): {np.mean(mc_scores):.2f} / {np.std(mc_scores):.2f}")


if __name__ == "__main__":
    # NOTE: You must run this script with your database and query files:
    # python problem1.py database.fasta query.fasta
    # Assuming files are passed as arguments or hardcoded for execution environment
    database_file = "database.fasta"
    query_file = "query.fasta"
    main(database_file, query_file)