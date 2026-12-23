"""
Find the Algorithm Inside a Network: Causal Abstraction and Distributed Alignment Search from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Find the algorithm inside a network: causal abstraction with distributed alignment search, on CPU.

Story: a card game whose answer is computed in two stages (two duel outcomes U and V, then a lookup in a payout
table) is written as a causal model. A small MLP that sees every card as a vector of random numbers is trained to
give the prize and nothing else. Then the question is where U and V are inside it. Copying raw coordinates of its
12-number hidden vector from a source run into a base run (an interchange intervention) is scored against what the
algorithm says should happen, on three kinds of base and source pairs. A greedy search looks for the best sets of raw
coordinates. Distributed alignment search then learns an orthogonal rotation of the hidden vector, with the network
frozen, so that 2 rotated coordinates act as U and the next 2 as V. The control runs the same search for a rival
algorithm that gives the same prize on every input but keeps the sum and the difference of the two outcomes: a method
that scored high for it as well would prove nothing. The last section says which statements this run supports.
"""
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


N_SYMBOLS = 9        # the cards are numbered 0..8; a card's strength is its number modulo 3 (0 weak, 1 medium, 2 strong)

# PAYOUT[U][V] is the prize (0, 1 or 2) when the first duel ends with outcome U and the second with outcome V.
# Duel outcomes: 0 = draw, 1 = the first card is stronger, 2 = the second card is stronger.
PAYOUT = ((0, 1, 2),
          (2, 2, 0),
          (1, 0, 1))

SEED = 0
K = 2                                   # coordinates per variable: raw ones in the small search, rotated ones in DAS
KINDS = ("random", "isolated", "contested")
MARGIN = 0.05                           # accuracy differences under this are not read as differences


def score(pair_sets, intervene):
    """One row of the table: for every kind of pair and every variable, the interchange accuracy of the
    intervention `intervene(i, pairs) -> logits` against the pairs' counterfactual labels."""
    with torch.no_grad():
        return {kind: [interchange_accuracy(intervene(i, p), p["label"]) for i, p in enumerate(sets)]
                for kind, sets in pair_sets.items()}


def show(name, row):
    cells = "    ".join("  ".join(f"{v:.3f}" for v in row[kind]) for kind in KINDS)
    print(f"      {name:42s}{cells}")


def header(a, b):
    print(f"      {'':42s}" + "    ".join(f"{kind:^12s}" for kind in KINDS))
    print(f"      {'':42s}" + "    ".join(f"{a:^5s}  {b:^5s}" for _ in KINDS))


def main():
    # One thread: the matrices are small, and the run is the same from one machine to the next.
    torch.set_num_threads(1)
    t0 = time.time()

    # ---- 1. the task and its two algorithms ----
    data = make_data(SEED)
    inputs = torch.cat([data["train"], data["held_out"]])
    agree = int((rival_algorithm(inputs)["O"] == run_algorithm(inputs)["O"]).sum())
    print(f"[1] Task: two duels and a payout table. {len(inputs)} inputs, {len(data['train'])} for training,"
          f" {len(data['held_out'])} held out.")
    print(f"    Algorithm: U = duel(a, b), V = duel(c, d), prize = PAYOUT[U][V].")
    print(f"    Rival: P = (U + V) mod 3, Q = (U - V) mod 3, prize from P and Q. Same prize on {agree} of {len(inputs)} inputs.")

    # ---- 2. the network ----
    torch.manual_seed(SEED)
    model = DuelNet(data["table"])
    t = time.time()
    losses = train_network(model, data["train"], run_algorithm(data["train"])["O"],
                           generator=torch.Generator().manual_seed(SEED + 1))
    with torch.no_grad():
        accuracy = interchange_accuracy(model(data["held_out"]), run_algorithm(data["held_out"])["O"])
    trained = [p.detach().clone() for p in model.parameters()]
    sizes = f"{model.features.in_features} -> {model.features.out_features} -> {model.write.out_features} -> {model.read.out_features} -> {model.out.out_features}"
    print(f"\n[2] Network: {sizes}, {sum(p.numel() for p in model.parameters()):,} parameters. Each card is a vector of"
          f" {data['table'].shape[1]} random numbers.")
    print(f"    {len(losses)} AdamW steps ({time.time() - t:.1f}s): loss {losses[0]:.3f} -> {sum(losses[-50:]) / 50:.4f}."
          f" Accuracy on the held-out inputs: {accuracy:.3f}.")

    # ---- 3. the three searches (the table below is printed once all of them are done) ----
    t = time.time()
    real = alignment_search(model, data, run_algorithm, ("U", "V"), k=K, seed=SEED + 3)
    t_real = time.time() - t
    pairs = real["pairs"]                                   # held-out pairs: every row of the table is scored on these
    g = torch.Generator().manual_seed(SEED + 2)
    fit = [make_pairs(data["train"], 2000, name, g) for name in ("U", "V")]
    small = greedy_alignment(model, fit, max_size=K)
    free = greedy_alignment(model, fit)
    t = time.time()
    rival = alignment_search(model, data, rival_algorithm, ("P", "Q"), k=K, seed=SEED + 4)
    t_rival = time.time() - t

    with torch.no_grad():
        R = real["rotation"]()
        R_start = Rotation(R.shape[0], SEED + 3)()          # where the search started
        orth = float((R @ R.T - torch.eye(R.shape[0], dtype=R.dtype)).abs().max())
    moved = max(float((a - b).abs().max()) for a, b in zip(trained, model.parameters()))
    rows = {
        "nothing": score(pairs, lambda i, p: model(p["base"])),
        "whole": score(pairs, lambda i, p: model(p["source"])),
        "small": score(pairs, lambda i, p: patch_neurons(model, p["base"], p["source"], small[i])),
        "free": score(pairs, lambda i, p: patch_neurons(model, p["base"], p["source"], free[i])),
        "start": score(pairs, lambda i, p: rotated_interchange(model, R_start, p["base"], p["source"], i * K, (i + 1) * K)),
        "das": {kind: list(real["iia"][kind].values()) for kind in KINDS},
    }
    n_eval = len(pairs["random"][0]["label"])

    print(f"\n[3] Interchange intervention accuracy for U and V on pairs of held-out inputs ({n_eval} pairs per cell).")
    print("    random: any base and source. isolated: only the target variable differs and the prize must change.")
    print("    contested: the right prize differs from the base's prize and from the source's prize.")
    header("U", "V")
    show("do nothing", rows["nothing"])
    show("copy the whole hidden vector", rows["whole"])
    show(f"best {K} raw coordinates per variable", rows["small"])
    show(f"best raw coordinate sets ({len(free[0])} and {len(free[1])})", rows["free"])
    show(f"{K} rotated coordinates, before the search", rows["start"])
    show(f"{K} rotated coordinates, after the search", rows["das"])
    print(f"    Raw coordinates were chosen by greedy search on 2000 pairs of training inputs per variable:"
          f" {small[0]} and {small[1]};")
    print(f"    without a size limit {free[0]} and {free[1]}.")
    print(f"    The rotation was trained for {len(real['losses'])} Adam steps with the network frozen ({t_real:.1f}s):"
          f" loss {real['losses'][0]:.2f} -> {sum(real['losses'][-20:]) / 20:.3f}.")
    print(f"    Largest entry of R R^T - I: {orth:.1e}. Largest change of a network weight during the searches: {moved:.1e}.")

    # ---- 4. the control ----
    rival_rows = {
        "nothing": score(rival["pairs"], lambda i, p: model(p["base"])),
        "whole": score(rival["pairs"], lambda i, p: model(p["source"])),
        "das": {kind: list(rival["iia"][kind].values()) for kind in KINDS},
    }
    print(f"\n[4] Control: the same search for the rival algorithm ({len(rival['losses'])} steps, {t_rival:.1f}s),"
          " scored on pairs labelled by the rival.")
    header("P", "Q")
    show("do nothing", rival_rows["nothing"])
    show("copy the whole hidden vector", rival_rows["whole"])
    show(f"{K} rotated coordinates, after the search", rival_rows["das"])
    print(f"    Loss of the rival's search: {rival['losses'][0]:.2f} -> {sum(rival['losses'][-20:]) / 20:.2f}.")

    # ---- 5. what the numbers support ----
    das_low = min(min(v) for v in rows["das"].values())
    free_contested, small_contested = max(rows["free"]["contested"]), max(rows["small"]["contested"])
    das_contested = min(rows["das"]["contested"])
    rival_random, rival_contested = max(rival_rows["das"]["random"]), max(rival_rows["das"]["contested"])
    trivial = max(max(rival_rows["nothing"]["random"]), max(rival_rows["whole"]["random"]))
    print(f"\n[5] What this run supports (one seed; differences under {MARGIN} are not read):")
    print(f"    - The network solves the task on inputs it never saw: {accuracy:.3f}"
          f" ({'shown' if accuracy >= 0.99 else 'NOT shown'}).")
    print(f"    - Two raw coordinates do not hold a duel outcome: at most {small_contested:.3f} on contested pairs"
          f" ({'shown' if small_contested < das_contested - MARGIN else 'NOT shown'}).")
    print(f"    - The best raw coordinate sets the greedy search found ({len(free[0]) + len(free[1])} of {R.shape[0]} coordinates) fall short of"
          f" {2 * K} rotated dimensions")
    print(f"      on contested pairs: at most {free_contested:.3f} against {das_contested:.3f}"
          f" ({'shown' if free_contested < das_contested - MARGIN else 'NOT shown, no clear gap'}).")
    print(f"    - {K} rotated coordinates per variable act as U and V: at least {das_low:.3f} on every kind of pair"
          f" ({'shown' if das_low >= 0.95 else 'NOT shown'}).")
    print(f"    - The search does not score high for the rival: at most {rival_random:.3f} on random pairs, where a trivial"
          f" intervention reaches {trivial:.3f},")
    print(f"      and at most {rival_contested:.3f} on contested pairs"
          f" ({'shown' if rival_random < min(rows['das']['random']) - 0.2 and rival_contested < 0.2 else 'NOT shown'}).")
    print("    The two algorithms give the same prize on every input, so no test of inputs and outputs separates them.")
    print("    The interventions do: this hidden vector is organized around the two duel outcomes, not around their")
    print("    sum and difference. The claim is about this network, this layer and these pairs. Another seed gives")
    print("    another network: change SEED and read the table again before trusting any single number.")
    print(f"\n[done in {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()

