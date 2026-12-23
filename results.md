# Results

```
[1] Task: two duels and a payout table. 6561 inputs, 3000 for training, 3561 held out.
    Algorithm: U = duel(a, b), V = duel(c, d), prize = PAYOUT[U][V].
    Rival: P = (U + V) mod 3, Q = (U - V) mod 3, prize from P and Q. Same prize on 6561 of 6561 inputs.

[2] Network: 32 -> 48 -> 12 -> 48 -> 3, 2,943 parameters. Each card is a vector of 8 random numbers.
    1400 AdamW steps (2.0s): loss 1.118 -> 0.0006. Accuracy on the held-out inputs: 1.000.

[3] Interchange intervention accuracy for U and V on pairs of held-out inputs (2000 pairs per cell).
    random: any base and source. isolated: only the target variable differs and the prize must change.
    contested: the right prize differs from the base's prize and from the source's prize.
                                                   random         isolated       contested  
                                                  U      V        U      V        U      V  
      do nothing                                0.341  0.500    0.000  0.000    0.000  0.000
      copy the whole hidden vector              0.472  0.337    1.000  1.000    0.000  0.000
      best 2 raw coordinates per variable       0.501  0.762    0.174  0.512    0.309  0.488
      best raw coordinate sets (7 and 5)        0.954  0.958    0.981  0.958    0.895  0.893
      2 rotated coordinates, before the search  0.390  0.555    0.051  0.079    0.066  0.146
      2 rotated coordinates, after the search   1.000  1.000    1.000  1.000    1.000  1.000
    Raw coordinates were chosen by greedy search on 2000 pairs of training inputs per variable: [6, 10] and [3, 8];
    without a size limit [0, 1, 2, 5, 6, 9, 10] and [3, 4, 7, 8, 11].
    The rotation was trained for 300 Adam steps with the network frozen (0.3s): loss 7.25 -> 0.004.
    Largest entry of R R^T - I: 2.8e-15. Largest change of a network weight during the searches: 0.0e+00.

[4] Control: the same search for the rival algorithm (300 steps, 0.3s), scored on pairs labelled by the rival.
                                                   random         isolated       contested  
                                                  P      Q        P      Q        P      Q  
      do nothing                                0.477  0.717    0.000  0.000    0.000  0.000
      copy the whole hidden vector              0.686  0.508    1.000  1.000    0.000  0.000
      2 rotated coordinates, after the search   0.631  0.661    0.665  0.403    0.000  0.000
    Loss of the rival's search: 12.48 -> 7.03.

[5] What this run supports (one seed; differences under 0.05 are not read):
    - The network solves the task on inputs it never saw: 1.000 (shown).
    - Two raw coordinates do not hold a duel outcome: at most 0.488 on contested pairs (shown).
    - The best raw coordinate sets the greedy search found (12 of 12 coordinates) fall short of 4 rotated dimensions
      on contested pairs: at most 0.895 against 1.000 (shown).
    - 2 rotated coordinates per variable act as U and V: at least 1.000 on every kind of pair (shown).
    - The search does not score high for the rival: at most 0.661 on random pairs, where a trivial intervention reaches 0.717,
      and at most 0.000 on contested pairs (shown).
    The two algorithms give the same prize on every input, so no test of inputs and outputs separates them.
    The interventions do: this hidden vector is organized around the two duel outcomes, not around their
    sum and difference. The claim is about this network, this layer and these pairs. Another seed gives
    another network: change SEED and read the table again before trusting any single number.

[done in 3s]
```
