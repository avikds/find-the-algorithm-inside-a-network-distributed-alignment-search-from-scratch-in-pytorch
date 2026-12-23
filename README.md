# Find the Algorithm Inside a Network: Causal Abstraction and Distributed Alignment Search from Scratch in PyTorch

A network can give the right answers without telling you how it gets them. Causal abstraction is a way to test a specific claim about the how: that the network computes the same intermediate values as a given algorithm, in some part of its hidden state. This project builds the whole test from scratch in PyTorch on CPU, on a task small enough to train in seconds, and ends with the method that makes the test work on real networks: distributed alignment search (Geiger et al., 2023).

The task is a card game. Four cards make an input. The first two fight a duel, the last two fight a second duel, and the two outcomes are looked up in a fixed payout table. The algorithm has two intermediate variables, U and V (the two outcomes), and one output. You write it as a causal model whose variables can be forced, and build base and source pairs with the label the algorithm predicts when one variable is taken from the source. You train a small MLP that never sees a card's number, only a random vector per card, and reaches full accuracy on inputs it never saw.

Then you ask where U and V are. You copy hidden coordinates from the source run into the base run (an interchange intervention) and measure how often the network's new answer matches the algorithm's prediction: the interchange intervention accuracy, IIA. You search for the best sets of raw coordinates. You learn an orthogonal rotation of the hidden vector, with the network frozen, so that swapping 2 rotated coordinates acts like swapping U and the next 2 like swapping V. Last, you run the same search for a rival algorithm that gives the same answer on all 6,561 inputs but stores the sum and the difference of the two outcomes, which is the control: a search that scored high for it too would prove nothing.

Three kinds of pairs are scored, because the choice of pairs decides what an IIA number means: random pairs, isolated pairs (only the target variable differs between base and source, and the answer must change), and contested pairs (the right answer differs from both the base's answer and the source's, so neither doing nothing nor copying everything can be right).

In one run of the final script on the site's CPU image (about 5 seconds, seed 0) the network answers all 3,561 held-out inputs correctly (accuracy 1.000). Interchange intervention accuracy is then measured on 2,000 pairs of held-out inputs per cell, for U and for V. Doing nothing scores 0.341 and 0.500 on random pairs and 0 on isolated and contested pairs. Copying the whole hidden vector scores 0.472 and 0.337 on random pairs, 1 on isolated pairs and 0 on contested pairs. The best 2 raw coordinates per variable reach 0.501 and 0.762 on random pairs and 0.309 and 0.488 on contested pairs. The best raw coordinate sets that a greedy search finds (7 and 5 of the 12 coordinates) reach 0.954 and 0.958 on random pairs and 0.895 and 0.893 on contested pairs. After 300 steps of distributed alignment search, 2 rotated coordinates per variable score 1.000 on all three kinds of pairs for both variables. The same search for the rival algorithm scores 0.631 and 0.661 on random pairs, which is below what copying everything (0.686) or doing nothing (0.717) gets there, 0.665 and 0.403 on isolated pairs, and 0.000 on contested pairs.

Twelve seeds (0 to 11) on a laptop CPU tell the same story with different digits. The rotation scored at least 0.976 on random pairs and 0.952 on contested pairs, and above 0.99 on ten of the twelve seeds. The greedy coordinate sets scored between 0.49 and 0.91 on contested pairs, and seed 0, the script's default, is one of the two seeds where they do best. The rival never scored above 0.68 on random pairs and scored 0.000 on contested pairs every time. Two choices in the network help the rotation find clean subspaces: weight decay, and an orthogonal initialization of the two linear maps around the hidden vector. In trial runs with the default initialization the search scored as low as 0.65 on one seed of sixteen. An orthogonal rotation can only separate variables whose directions in the hidden vector are close to perpendicular, and that is a limit of the method, not of the network.

This is an implementation of published methods at small scale, not a reproduction of any paper's results. The network, the task, the sizes and the search for raw coordinates are this project's own choices.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** run_algorithm
- [x] **2.** interchange_label
- [x] **3.** make_pairs
- [x] **4.** make_data
- [x] **5.** DuelNet
- [x] **6.** train_network
- [x] **7.** patch_neurons
- [x] **8.** greedy_alignment
- [x] **9.** Rotation
- [x] **10.** rotated_interchange
- [x] **11.** train_das
- [x] **12.** rival_algorithm
- [x] **13.** alignment_search

---

Built on Deep-ML.
