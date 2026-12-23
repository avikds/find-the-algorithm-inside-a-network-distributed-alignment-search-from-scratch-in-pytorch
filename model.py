"""
Find the Algorithm Inside a Network: Causal Abstraction and Distributed Alignment Search from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - run_algorithm
import torch

def run_algorithm(x, do=None):
    """
    Run the card-game algorithm as a causal model.

    Each input row contains four cards (a, b, c, d).
    Card strength is determined by card % 3.

    Intermediate variables:
        U = duel(a, b)
        V = duel(c, d)

    Duel outcomes:
        0: Draw (equal strengths)
        1: First card wins (first strength is greater)
        2: Second card wins (second strength is greater)

    Final output:
        O = PAYOUT[U][V]

    Args:
        x (torch.Tensor): Integer tensor of shape (N, 4).
        do (dict, optional): Hard interventions forcing "U" and/or "V"
            to either an integer or an integer tensor of shape (N,).

    Returns:
        dict: A dictionary containing:
            "U": int64 tensor of shape (N,)
            "V": int64 tensor of shape (N,)
            "O": int64 tensor of shape (N,)

    Raises:
        ValueError: If do contains keys other than "U" and "V".
        ValueError: If an intervention tensor has an invalid shape.
    """

    # Treat None as an empty intervention dictionary.
    if do is None:
        do = {}

    # Validate intervention keys.
    invalid_keys = set(do.keys()) - {"U", "V"}

    if invalid_keys:
        raise ValueError(f"Invalid intervention keys: {invalid_keys}")

    N = x.shape[0]

    # Convert card numbers into strengths.
    strengths = x % 3

    # Define the duel operation.
    def duel(first, second):
        """
        Determine the outcome of a duel between two cards.
        """
        return torch.where(
            first == second,
            0,
            torch.where(first > second, 1, 2)
        )

    # Compute the two intermediate causal variables.
    U = duel(strengths[:, 0], strengths[:, 1])
    V = duel(strengths[:, 2], strengths[:, 3])

    # Apply hard interventions, if provided.
    for variable in ("U", "V"):
        if variable in do:

            # Convert the intervention value to an int64 tensor.
            forced_value = torch.as_tensor(
                do[variable],
                dtype=torch.int64,
                device=x.device
            )

            # A scalar intervention forces the same value in every row.
            if forced_value.ndim == 0:
                forced_value = forced_value.expand(N)

            # Otherwise, require one intervention value per input row.
            elif forced_value.shape != (N,):
                raise ValueError(
                    f"Intervention for {variable} must be an integer "
                    f"or a tensor of shape ({N},)."
                )

            # Replace the corresponding causal variable.
            if variable == "U":
                U = forced_value
            else:
                V = forced_value

    # Convert the payout table to an int64 tensor on the input device.
    payout_table = torch.as_tensor(
        PAYOUT,
        dtype=torch.int64,
        device=x.device
    )

    # Recompute the final output using the possibly intervened variables.
    O = payout_table[U, V]

    return {
        "U": U.to(torch.int64),
        "V": V.to(torch.int64),
        "O": O.to(torch.int64)
    }

# Step 2 - interchange_label
def interchange_label(base, source, variables, algorithm=None):
    """
    Compute the counterfactual output for a base-source input pair
    by swapping selected intermediate variables from the source.

    Args:
        base (torch.Tensor): Base inputs of shape (N, 4).
        source (torch.Tensor): Source inputs of shape (N, 4).
        variables (str, list, or tuple): Names of the variables to interchange.
            A single variable name (e.g., "U") or multiple names
            (e.g., ["U", "V"]). An empty list or tuple is also allowed.
        algorithm (callable, optional): Algorithm with interface
            algorithm(x, do=None). Defaults to run_algorithm.

    Returns:
        torch.Tensor: Counterfactual outputs under the interchange
            intervention, as an int64 tensor of shape (N,).
    """

    # Use the default causal algorithm if no custom algorithm is provided.
    if algorithm is None:
        algorithm = run_algorithm

    # Normalize the variable names into a tuple.
    # A string must be treated as one variable, not as an iterable of characters.
    if isinstance(variables, str):
        variables = (variables,)
    elif isinstance(variables, (list, tuple)):
        variables = tuple(variables)
    else:
        raise TypeError("variables must be a string, list, or tuple.")

    # Run the algorithm on the source inputs without interventions.
    source_outputs = algorithm(source, do=None)

    # Collect the selected intermediate-variable values from the source.
    # These values will be used to intervene on the base inputs.
    interventions = {
        variable: source_outputs[variable]
        for variable in variables
    }

    # Run the algorithm on the base inputs with the selected variables
    # forced to their corresponding values from the source inputs.
    base_outputs = algorithm(base, do=interventions)

    # Return the counterfactual output as an int64 tensor.
    return base_outputs["O"].to(dtype=torch.int64)

# Step 3 - make_pairs
def make_pairs(pool, n, variable, generator, kind="random", algorithm=None):
    """
    Generate base-source input pairs and label them using
    counterfactual interchange interventions.

    Args:
        pool (torch.Tensor): Integer tensor of shape (M, 4) containing
            the pool of possible four-card inputs.
        n (int): Number of pairs to generate.
        variable (str): Name of the intermediate variable to interchange.
        generator (torch.Generator): Random number generator used for
            reproducible sampling.
        kind (str): Pair sampling strategy:
            - "random": Randomly sampled pairs without filtering.
            - "isolated": Keeps pairs where only the target intermediate
              variable differs and the counterfactual answer changes.
            - "contested": Keeps pairs where the counterfactual answer
              differs from both the base and source outputs.
        algorithm (callable, optional): Causal algorithm with interface
            algorithm(x, do=None). Defaults to run_algorithm.

    Returns:
        dict: Dictionary containing:
            "base": Base inputs, int64 tensor of shape (n, 4).
            "source": Source inputs, int64 tensor of shape (n, 4).
            "label": Counterfactual labels, int64 tensor of shape (n,).
            "variable": Name of the intervened variable.

    Raises:
        ValueError: If kind is not one of the supported sampling strategies.
        ValueError: If 100 rounds are insufficient to generate n filtered pairs.
    """

    # Use the default causal algorithm when no custom algorithm is provided.
    if algorithm is None:
        algorithm = run_algorithm

    # Validate the sampling strategy.
    if kind not in ("random", "isolated", "contested"):
        raise ValueError(
            f"Invalid kind: {kind}. "
            "Choose 'random', 'isolated', or 'contested'."
        )

    M = pool.shape[0]

    # Handle the case where no pairs are requested.
    if n == 0:
        return {
            "base": pool[:0].to(torch.int64),
            "source": pool[:0].to(torch.int64),
            "label": torch.empty(
                (0,), dtype=torch.int64, device=pool.device
            ),
            "variable": variable
        }

    # ---------------------------------------------------------
    # Random pair generation
    # ---------------------------------------------------------
    if kind == "random":

        # Draw base indices first, followed by source indices.
        # Both draws use the same generator for reproducibility.
        base_idx = torch.randint(
            0, M, (n,), generator=generator
        )

        source_idx = torch.randint(
            0, M, (n,), generator=generator
        )

        # Retrieve the corresponding input pairs.
        base = pool[base_idx]
        source = pool[source_idx]

        # Calculate counterfactual labels through interchange intervention.
        label = interchange_label(
            base,
            source,
            variable,
            algorithm=algorithm
        )

        return {
            "base": base.to(torch.int64),
            "source": source.to(torch.int64),
            "label": label.to(torch.int64),
            "variable": variable
        }

    # ---------------------------------------------------------
    # Isolated and contested pair generation
    # ---------------------------------------------------------

    # Store accepted pairs from successive sampling rounds.
    base_parts = []
    source_parts = []
    label_parts = []

    total_kept = 0

    # Each round generates 8 * n candidate pairs.
    candidates_per_round = 8 * n

    # Try at most 100 rounds to collect enough valid pairs.
    for _ in range(100):

        # Draw base indices first and source indices second.
        base_idx = torch.randint(
            0, M, (candidates_per_round,), generator=generator
        )

        source_idx = torch.randint(
            0, M, (candidates_per_round,), generator=generator
        )

        # Retrieve candidate base and source inputs.
        base = pool[base_idx]
        source = pool[source_idx]

        # Calculate the counterfactual labels.
        label = interchange_label(
            base,
            source,
            variable,
            algorithm=algorithm
        )

        # Run the algorithm independently on both inputs.
        base_outputs = algorithm(base, do=None)
        source_outputs = algorithm(source, do=None)

        # -----------------------------------------------------
        # Construct the filtering condition.
        # -----------------------------------------------------

        # The counterfactual label must differ from the base output.
        valid = label != base_outputs["O"]

        if kind == "isolated":

            # All intermediate variables other than the target
            # variable must remain unchanged between base and source.
            for other_variable in base_outputs:

                if other_variable == "O" or other_variable == variable:
                    continue

                valid = valid & (
                    base_outputs[other_variable]
                    == source_outputs[other_variable]
                )

        elif kind == "contested":

            # The counterfactual label must also differ from
            # the algorithm's original output on the source input.
            valid = valid & (
                label != source_outputs["O"]
            )

        # -----------------------------------------------------
        # Keep valid candidate pairs in their original order.
        # -----------------------------------------------------

        valid_indices = torch.nonzero(
            valid, as_tuple=True
        )[0]

        if valid_indices.numel() > 0:

            base_parts.append(base[valid_indices])
            source_parts.append(source[valid_indices])
            label_parts.append(label[valid_indices])

            total_kept += valid_indices.numel()

        # Stop once at least n valid pairs have been collected.
        if total_kept >= n:
            break

    # Raise an error if 100 rounds were insufficient.
    if total_kept < n:
        raise ValueError(
            f"Could not generate {n} valid '{kind}' pairs "
            f"for variable '{variable}' within 100 rounds."
        )

    # Combine accepted candidates from all sampling rounds.
    base_result = torch.cat(base_parts, dim=0)[:n]
    source_result = torch.cat(source_parts, dim=0)[:n]
    label_result = torch.cat(label_parts, dim=0)[:n]

    return {
        "base": base_result.to(torch.int64),
        "source": source_result.to(torch.int64),
        "label": label_result.to(torch.int64),
        "variable": variable
    }

# Step 4 - make_data
def make_data(seed, n_train=3000, dim=8):
    """
    Generate random card embeddings and split all possible card inputs
    into training and held-out datasets.

    Args:
        seed (int): Random seed for reproducibility.
        n_train (int): Number of inputs assigned to the training set.
        dim (int): Dimensionality of each card's embedding vector.

    Returns:
        dict: Contains:
            "table": Random card embeddings of shape (9, dim), float64.
            "train": Training inputs of shape (n_train, 4).
            "held_out": Held-out inputs of shape (6561 - n_train, 4).
    """

    # Create a local random number generator using the specified seed.
    g = torch.Generator().manual_seed(seed)

    # Generate one random embedding vector for each card.
    # Each card is represented by a dim-dimensional float64 vector.
    table = torch.randn(
        N_SYMBOLS,
        dim,
        generator=g,
        dtype=torch.float64
    )

    # Generate all possible four-card inputs in Cartesian product order.
    c = torch.arange(N_SYMBOLS)
    inputs = torch.cartesian_prod(c, c, c, c)

    # Randomly permute all inputs using the same generator.
    perm = torch.randperm(
        N_SYMBOLS ** 4,
        generator=g
    )

    # Split the shuffled inputs into training and held-out datasets.
    train = inputs[perm[:n_train]]
    held_out = inputs[perm[n_train:]]

    return {
        "table": table,
        "train": train,
        "held_out": held_out
    }

# Step 5 - DuelNet
import torch.nn as nn
import torch.nn.functional as F


class DuelNet(nn.Module):
    """
    Neural network for the four-card duel prediction task.

    Each card is represented by a fixed random embedding vector.
    The network processes the four embeddings and produces a
    12-dimensional hidden representation that can be extracted
    and modified for causal interchange interventions.

    Architecture:
        features: Linear(4 * dim, width)
        write:    Linear(width, d_hidden)
        read:     Linear(d_hidden, width)
        out:      Linear(width, n_out)

    The network uses float64 parameters and orthogonal initialization
    for the write and read weight matrices.
    """

    def __init__(self, table, width=48, d_hidden=12, n_out=3):
        super().__init__()

        # Determine the dimensionality of each card embedding.
        dim = table.shape[1]

        # Register a copy of the card embedding table as a buffer.
        # This is not a trainable parameter.
        self.register_buffer("table", table.clone())

        # Define the four linear layers in the required order.
        self.features = nn.Linear(4 * dim, width)
        self.write = nn.Linear(width, d_hidden)
        self.read = nn.Linear(d_hidden, width)
        self.out = nn.Linear(width, n_out)

        # Convert all parameters and buffers to float64.
        self.double()

        # Apply orthogonal initialization to the write and read weights.
        nn.init.orthogonal_(self.write.weight)
        nn.init.orthogonal_(self.read.weight)

    def embed(self, x):
        """
        Convert four card indices into concatenated embedding vectors.

        Args:
            x (torch.Tensor): Integer tensor of shape (N, 4).

        Returns:
            torch.Tensor: Embedded inputs of shape (N, 4 * dim).
        """

        # Look up the embedding of each card and concatenate
        # the four embedding vectors in the order a, b, c, d.
        return self.table[x].reshape(x.shape[0], -1)

    def hidden(self, x):
        """
        Compute the 12-dimensional hidden representation.

        Args:
            x (torch.Tensor): Integer tensor of shape (N, 4).

        Returns:
            torch.Tensor: Hidden representation of shape (N, d_hidden).

        Note:
            No activation function is applied after the write layer.
        """

        # Embed the four cards.
        e = self.embed(x)

        # Apply the feature transformation followed by ReLU.
        features = F.relu(self.features(e))

        # Project the features into the hidden representation.
        # The resulting hidden vector has no additional activation.
        h = self.write(features)

        return h

    def readout(self, h):
        """
        Convert a hidden representation into output logits.

        Args:
            h (torch.Tensor): Hidden tensor of shape (N, d_hidden).

        Returns:
            torch.Tensor: Output logits of shape (N, n_out).
        """

        # Project the hidden representation into the read layer.
        read_features = self.read(h)

        # Apply ReLU and compute the final output logits.
        return self.out(F.relu(read_features))

    def forward(self, x):
        """
        Perform a complete forward pass through the network.

        Args:
            x (torch.Tensor): Integer tensor of shape (N, 4).

        Returns:
            torch.Tensor: Output logits of shape (N, n_out).
        """

        return self.readout(self.hidden(x))

# Step 6 - train_network
def train_network(
    model,
    x,
    y,
    steps=1400,
    lr=0.01,
    weight_decay=0.1,
    batch_size=128,
    generator=None
):
    """
    Train the neural network using AdamW and cross-entropy loss.

    At each training step:
        1. Update the learning rate using a linear decay schedule.
        2. Randomly sample a mini-batch of input indices.
        3. Compute the cross-entropy loss.
        4. Record the loss before updating the model parameters.
        5. Perform one optimizer update.

    Args:
        model (nn.Module): Neural network to train.
        x (torch.Tensor): Integer training inputs of shape (M, 4).
        y (torch.Tensor): Integer target labels of shape (M,).
        steps (int): Number of optimization steps.
        lr (float): Initial learning rate.
        weight_decay (float): AdamW weight decay coefficient.
        batch_size (int): Number of samples in each mini-batch.
        generator (torch.Generator, optional): Random generator
            used for reproducible mini-batch sampling.

    Returns:
        list: Loss values recorded before each parameter update,
            with one Python float per training step.
    """

    # Initialize the AdamW optimizer.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    # Store the training loss at every optimization step.
    losses = []

    # Perform the specified number of training steps.
    for step in range(steps):

        # Linearly decay the learning rate from lr to approximately
        # 5% of its initial value over the training steps.
        current_lr = lr * (1 - 0.95 * step / steps)

        # Update the learning rate for every optimizer parameter group.
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        # Randomly sample mini-batch indices using the supplied generator.
        # Sampling is performed with replacement.
        idx = torch.randint(
            0,
            len(x),
            (batch_size,),
            generator=generator
        )

        # Compute the predictions for the selected mini-batch.
        predictions = model(x[idx])

        # Calculate the cross-entropy loss.
        loss = F.cross_entropy(predictions, y[idx])

        # Record the loss before updating the model parameters.
        losses.append(float(loss.item()))

        # Clear gradients from the previous optimization step.
        optimizer.zero_grad()

        # Backpropagate the loss.
        loss.backward()

        # Update the model parameters using AdamW.
        optimizer.step()

    return losses

# Step 7 - patch_neurons
def patch_neurons(model, base, source, neurons):
    """
    Perform an interchange intervention on selected hidden coordinates.

    Replace the selected coordinates of the base hidden representation
    with the corresponding coordinates from the source representation.

    Args:
        model: Neural network with hidden() and readout() methods.
        base (torch.Tensor): Base inputs of shape (N, 4).
        source (torch.Tensor): Source inputs of shape (N, 4).
        neurons (list, tuple, or range): Hidden coordinate indices to patch.

    Returns:
        torch.Tensor: Patched output logits of shape (N, n_out).
    """

    # Compute hidden representations for both inputs.
    base_hidden = model.hidden(base)
    source_hidden = model.hidden(source)

    # Clone the base hidden representation to avoid modifying it.
    patched_hidden = base_hidden.clone()

    # Replace the selected coordinates with source coordinates.
    neuron_indices = list(neurons)
    patched_hidden[:, neuron_indices] = source_hidden[:, neuron_indices]

    # Generate logits from the patched hidden representation.
    return model.readout(patched_hidden)


def interchange_accuracy(logits, labels):
    """
    Calculate Interchange Intervention Accuracy (IIA).

    Measures the fraction of predictions that match the
    counterfactual labels.

    Args:
        logits (torch.Tensor): Output logits of shape (N, n_out).
        labels (torch.Tensor): Target labels of shape (N,).

    Returns:
        float: Accuracy as a Python float, calculated in float64 precision.
    """

    # Predict the class with the largest logit.
    # torch.argmax selects the first index when logits are tied.
    predictions = logits.argmax(dim=1)

    # Compare predictions with labels and calculate accuracy
    # using float64 to avoid float32 precision errors.
    accuracy = (predictions == labels).to(torch.float64).mean()

    # Return a standard Python float.
    return accuracy.item()

# Step 8 - greedy_alignment
def greedy_alignment(model, pair_sets, max_size=None):
    """
    Search for the best disjoint sets of hidden coordinates corresponding
    to the variables represented by the supplied pair sets.

    The algorithm starts with empty coordinate sets and greedily adds
    one unused coordinate to one variable's set at each iteration.

    A move is selected by maximizing the total number of correctly
    predicted counterfactual labels across all pair sets.

    Tie-breaking:
        1. Choose the lowest pair-set index.
        2. Then choose the lowest coordinate index.

    The search continues until no further move is allowed, even when
    the selected move decreases the current score.

    The function returns the coordinate sets from the first point
    at which the highest score of the entire search was achieved.

    Args:
        model (nn.Module): Network providing hidden() and readout() methods.
        pair_sets (list): List of dictionaries, one per causal variable.
            Each dictionary must contain:
                "base": Base inputs of shape (N, 4).
                "source": Source inputs of shape (N, 4).
                "label": Counterfactual labels of shape (N,).
        max_size (int, optional): Maximum number of coordinates allowed
            in each variable's set. None means no per-set size limit.

    Returns:
        list: One sorted list of hidden coordinate indices per pair set.
              The returned coordinate sets are pairwise disjoint.
    """

    # Return immediately when no pair sets are provided.
    if len(pair_sets) == 0:
        return []

    # ---------------------------------------------------------
    # Step 1: Compute all hidden representations exactly once.
    # ---------------------------------------------------------

    cached = []

    with torch.no_grad():

        for pairs in pair_sets:

            # Compute the hidden representations of the base and source.
            base_hidden = model.hidden(pairs["base"])
            source_hidden = model.hidden(pairs["source"])

            # Store the hidden vectors and counterfactual labels.
            cached.append({
                "base_hidden": base_hidden,
                "source_hidden": source_hidden,
                "label": pairs["label"]
            })

        # Obtain the hidden dimensionality.
        d_hidden = cached[0]["base_hidden"].shape[1]

        # -----------------------------------------------------
        # Helper: Count correct counterfactual predictions.
        # -----------------------------------------------------

        def correct_count(v, neurons):
            """
            Count correctly predicted labels for pair set v
            after patching the specified hidden coordinates.
            """

            base_h = cached[v]["base_hidden"]
            source_h = cached[v]["source_hidden"]
            labels = cached[v]["label"]

            # Start with a copy of the base hidden representation.
            patched_hidden = base_h.clone()

            # Replace the selected coordinates with source values.
            if neurons:
                indices = sorted(neurons)

                patched_hidden[:, indices] = (
                    source_h[:, indices]
                )

            # Compute predictions from the patched hidden vectors.
            logits = model.readout(patched_hidden)
            predictions = logits.argmax(dim=1)

            # Return the total number of correct predictions.
            return int((predictions == labels).sum().item())

        # -----------------------------------------------------
        # Step 2: Initialize empty coordinate sets.
        # -----------------------------------------------------

        n_variables = len(pair_sets)

        sets = [set() for _ in range(n_variables)]

        # Calculate the initial score for every empty coordinate set.
        current_counts = [
            correct_count(v, sets[v])
            for v in range(n_variables)
        ]

        # Total score across all pair sets.
        current_score = sum(current_counts)

        # The empty sets are the first candidate for the best solution.
        best_score = current_score
        best_sets = [s.copy() for s in sets]

        # -----------------------------------------------------
        # Step 3: Greedily add unused coordinates.
        # -----------------------------------------------------

        while True:

            used_coordinates = set().union(*sets)

            best_move = None
            best_move_score = float("-inf")
            best_move_count = None

            # Examine moves in ascending variable and coordinate order.
            # Strict '>' comparison preserves the required tie-breaking.
            for v in range(n_variables):

                # Respect the optional maximum size of each coordinate set.
                if max_size is not None and len(sets[v]) >= max_size:
                    continue

                for j in range(d_hidden):

                    # A coordinate cannot belong to two variable sets.
                    if j in used_coordinates:
                        continue

                    # Evaluate the candidate set after adding coordinate j.
                    candidate_set = sets[v] | {j}

                    candidate_count = correct_count(v, candidate_set)

                    # Calculate the total score after this candidate move.
                    candidate_score = (
                        current_score
                        - current_counts[v]
                        + candidate_count
                    )

                    # Keep the highest-scoring allowed move.
                    # Iteration order resolves ties in favor of the
                    # lowest variable index and then the lowest coordinate.
                    if candidate_score > best_move_score:

                        best_move_score = candidate_score
                        best_move = (v, j)
                        best_move_count = candidate_count

            # Stop when no coordinate can be added to any set.
            if best_move is None:
                break

            # -------------------------------------------------
            # Step 4: Apply the selected move.
            # -------------------------------------------------

            v, j = best_move

            sets[v].add(j)

            # Update the score contribution of the modified pair set.
            current_counts[v] = best_move_count

            # Update the total score.
            current_score = best_move_score

            # -------------------------------------------------
            # Step 5: Preserve the first globally best solution.
            # -------------------------------------------------

            # Strict comparison ensures that an equal-scoring
            # later configuration never replaces the earlier one.
            if current_score > best_score:

                best_score = current_score
                best_sets = [s.copy() for s in sets]

    # Return sorted coordinate indices for every variable.
    return [
        sorted(neurons)
        for neurons in best_sets
    ]

# Step 9 - Rotation
class Rotation(nn.Module):
    """
    Learnable orthogonal rotation matrix parameterized by a
    skew-symmetric matrix.

    The rotation is computed as:

        R = exp(A - A.T)

    where A is a learnable float64 matrix.

    The matrix exponential of a skew-symmetric matrix produces
    an orthogonal matrix with determinant 1.

    Args:
        d (int): Dimension of the rotation matrix.
        seed (int): Random seed for reproducible initialization.
    """

    def __init__(self, d, seed=0):
        super().__init__()

        # Create a local random generator for reproducible initialization.
        g = torch.Generator().manual_seed(seed)

        # Initialize the learnable matrix A with scaled standard normal values.
        initial_A = 0.1 * torch.randn(
            d,
            d,
            generator=g,
            dtype=torch.float64
        )

        # Register A as the only trainable parameter.
        self.A = nn.Parameter(initial_A)

    def forward(self):
        """
        Compute the orthogonal rotation matrix from the current parameter A.

        Returns:
            torch.Tensor: Orthogonal float64 matrix of shape (d, d).
        """

        # Construct the skew-symmetric matrix.
        skew_symmetric = self.A - self.A.T

        # Compute the matrix exponential.
        # This is recomputed on every forward call so gradients
        # can flow back to the learnable parameter A.
        return torch.matrix_exp(skew_symmetric)

# Step 10 - rotated_interchange
def rotated_interchange(model, R, base, source, lo, hi):
    """
    Perform an interchange intervention on a slice of rotated
    hidden coordinates.

    The rotation matrix R defines the new coordinate directions.

    For a row-wise hidden representation h, the rotated representation
    is computed as:

        z = h @ R.T

    The coordinates in the interval [lo, hi) are replaced with
    the corresponding coordinates from the source representation.

    The patched representation is then rotated back:

        h_patched = z_patched @ R

    Args:
        model (nn.Module): Network providing hidden() and readout() methods.
        R (torch.Tensor): Orthogonal rotation matrix of shape (d, d).
        base (torch.Tensor): Base inputs of shape (N, 4).
        source (torch.Tensor): Source inputs of shape (N, 4).
        lo (int): Starting rotated coordinate index (inclusive).
        hi (int): Ending rotated coordinate index (exclusive).

    Returns:
        torch.Tensor: Output logits of shape (N, n_out).

    Note:
        No tensors are detached, allowing gradients to flow through
        the rotation matrix R during Distributed Alignment Search.
    """

    # Compute the hidden representations of the base and source inputs.
    h_base = model.hidden(base)
    h_source = model.hidden(source)

    # Rotate both hidden representations into the new coordinate system.
    z_base = h_base @ R.T
    z_source = h_source @ R.T

    # Validate the requested coordinate interval.
    d = z_base.shape[1]

    if not (0 <= lo <= hi <= d):
        raise ValueError(
            f"Invalid coordinate interval: lo={lo}, hi={hi}. "
            f"Expected 0 <= lo <= hi <= {d}."
        )

    # Replace the selected rotated coordinates with source coordinates.
    z_patched = torch.cat(
        (
            z_base[:, :lo],
            z_source[:, lo:hi],
            z_base[:, hi:]
        ),
        dim=1
    )

    # Rotate the patched representation back into the original space.
    h_patched = z_patched @ R

    # Compute the output logits from the patched hidden representation.
    return model.readout(h_patched)

# Step 11 - train_das
def train_das(
    model,
    rotation,
    pair_sets,
    k,
    steps=300,
    lr=0.02,
    batch_size=128,
    generator=None
):
    """
    Train an orthogonal rotation using Distributed Alignment Search (DAS).

    The neural network is frozen, and only the rotation parameters
    are optimized.

    Each pair set corresponds to one causal variable. Pair set i is
    assigned the rotated coordinate slice:

        [i * k, (i + 1) * k)

    At every optimization step:
        1. Update the learning rate using linear decay.
        2. Compute the current rotation matrix once.
        3. Sample a mini-batch from each pair set.
        4. Compute the interchange cross-entropy loss for each set.
        5. Sum the losses and perform one optimizer update.

    Args:
        model (nn.Module): Trained neural network with frozen parameters.
        rotation (Rotation): Learnable orthogonal rotation module.
        pair_sets (list): List of dictionaries containing:
            "base": Base inputs of shape (N, 4).
            "source": Source inputs of shape (N, 4).
            "label": Counterfactual labels of shape (N,).
        k (int): Number of rotated coordinates assigned to each variable.
        steps (int): Number of optimization steps.
        lr (float): Initial learning rate.
        batch_size (int): Number of pairs sampled from each pair set.
        generator (torch.Generator, optional): Random generator used
            for reproducible mini-batch sampling.

    Returns:
        list: Summed cross-entropy losses as Python floats,
              one value per optimization step.
    """

    # Freeze every parameter of the neural network.
    # Gradients will only be computed for the rotation parameters.
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # Initialize Adam to optimize only the rotation parameters.
    optimizer = torch.optim.Adam(
        rotation.parameters(),
        lr=lr
    )

    # Store the summed loss for each optimization step.
    losses = []

    # Perform the specified number of optimization steps.
    for step in range(steps):

        # Apply the prescribed linear learning-rate decay.
        current_lr = lr * (1 - 0.95 * step / steps)

        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        # Compute the rotation matrix once per optimization step.
        R = rotation()

        # Clear gradients from the previous optimization step.
        optimizer.zero_grad()

        # Collect the losses for all pair sets.
        step_losses = []

        # Process each causal variable's pair set in order.
        for i, pairs in enumerate(pair_sets):

            # Number of available pairs in the current pair set.
            n_i = len(pairs["base"])

            # Randomly sample mini-batch indices with replacement.
            idx = torch.randint(
                0,
                n_i,
                (batch_size,),
                generator=generator
            )

            # Assign this variable its designated rotated coordinate slice.
            lo = i * k
            hi = (i + 1) * k

            # Perform the rotated interchange intervention.
            logits = rotated_interchange(
                model,
                R,
                pairs["base"][idx],
                pairs["source"][idx],
                lo,
                hi
            )

            # Calculate cross-entropy against the counterfactual labels.
            loss_i = F.cross_entropy(
                logits,
                pairs["label"][idx]
            )

            step_losses.append(loss_i)

        # Sum the losses across all causal variables.
        total_loss = torch.stack(step_losses).sum()

        # Record the summed loss before updating the rotation.
        losses.append(float(total_loss.item()))

        # Backpropagate through the rotation matrix.
        total_loss.backward()

        # Update the rotation parameters using Adam.
        optimizer.step()

    return losses

# Step 12 - rival_algorithm
def rival_algorithm(x, do=None):
    """
    Run the rival causal algorithm for the four-card game.

    The rival algorithm uses the sum and difference of the original
    duel outcomes as its intermediate variables:

        P = (U + V) % 3
        Q = (U - V) % 3

    The original duel outcomes are reconstructed using:

        U_prime = 2 * (P + Q) % 3
        V_prime = 2 * (P - Q) % 3

    The final prize is obtained from PAYOUT[U_prime][V_prime].

    Args:
        x (torch.Tensor): Integer input tensor of shape (N, 4).
        do (dict, optional): Hard interventions forcing "P" and/or "Q"
            to an integer or an integer tensor of shape (N,).

    Returns:
        dict: Dictionary containing:
            "P": int64 tensor of shape (N,).
            "Q": int64 tensor of shape (N,).
            "O": int64 tensor of shape (N,).

    Raises:
        ValueError: If do contains keys other than "P" and "Q".
        ValueError: If an intervention tensor has an invalid shape.
    """

    # Treat None as an empty intervention dictionary.
    if do is None:
        do = {}

    # Validate the intervention keys.
    invalid_keys = set(do.keys()) - {"P", "Q"}

    if invalid_keys:
        raise ValueError(
            f"Invalid intervention keys: {invalid_keys}"
        )

    # Run the original algorithm to obtain the two duel outcomes.
    original = run_algorithm(x)

    U = original["U"]
    V = original["V"]

    # Compute the rival algorithm's intermediate variables.
    P = (U + V) % 3
    Q = (U - V) % 3

    N = x.shape[0]

    # Apply hard interventions on P and/or Q.
    for variable in ("P", "Q"):

        if variable in do:

            # Convert the forced value to an int64 tensor
            # on the same device as the input.
            forced_value = torch.as_tensor(
                do[variable],
                dtype=torch.int64,
                device=x.device
            )

            # A scalar intervention forces the same value in every row.
            if forced_value.ndim == 0:
                forced_value = forced_value.expand(N)

            # Otherwise, require one value for each input row.
            elif forced_value.shape != (N,):
                raise ValueError(
                    f"Intervention for {variable} must be an integer "
                    f"or a tensor of shape ({N},)."
                )

            # Replace the selected intermediate variable.
            if variable == "P":
                P = forced_value
            else:
                Q = forced_value

    # Reconstruct the original duel outcomes from P and Q.
    # Multiplication by 2 performs modular inversion of 2 modulo 3.
    U_prime = (2 * (P + Q)) % 3
    V_prime = (2 * (P - Q)) % 3

    # Convert the payout table to an int64 tensor on the input device.
    payout_table = torch.as_tensor(
        PAYOUT,
        dtype=torch.int64,
        device=x.device
    )

    # Compute the final prize using the reconstructed duel outcomes.
    O = payout_table[U_prime, V_prime]

    return {
        "P": P.to(torch.int64),
        "Q": Q.to(torch.int64),
        "O": O.to(torch.int64)
    }

# Step 13 - alignment_search
def alignment_search(
    model,
    data,
    algorithm,
    variables,
    k=2,
    steps=300,
    n_pairs=4000,
    n_eval=2000,
    seed=0
):
    """
    Run the complete Distributed Alignment Search experiment
    for a specified causal algorithm.

    The experiment consists of three stages:

        1. Generate random training pairs for each intermediate variable.
        2. Train an orthogonal rotation using Distributed Alignment Search.
        3. Evaluate the learned rotation on held-out pairs of three kinds:
           random, isolated, and contested.

    Each variable is assigned a separate slice of k rotated coordinates.

    Args:
        model (nn.Module): Trained neural network providing hidden()
            and readout() methods.
        data (dict): Dataset dictionary containing:
            "train": Training inputs of shape (M, 4).
            "held_out": Held-out inputs of shape (H, 4).
        algorithm (callable): Causal algorithm with interface
            algorithm(x, do=None).
        variables (list or tuple): Names of the intermediate variables
            in the order of their assigned rotated coordinate slices.
            Example: ("U", "V").
        k (int): Number of rotated coordinates assigned to each variable.
        steps (int): Number of DAS optimization steps.
        n_pairs (int): Number of random training pairs per variable.
        n_eval (int): Number of held-out evaluation pairs per variable
            and pair kind.
        seed (int): Random seed for reproducible pair generation
            and rotation initialization.

    Returns:
        dict: Dictionary containing:
            "rotation": The trained Rotation module.
            "losses": List of summed DAS training losses.
            "iia": Nested dictionary of held-out IIA scores:
                {kind: {variable_name: accuracy}}.
            "pairs": Nested dictionary of held-out evaluation pairs:
                {kind: [pair_set_1, pair_set_2, ...]}.
    """

    # Convert variable names to a tuple to preserve their order
    # throughout training and evaluation.
    variables = tuple(variables)

    # Create one random generator for the entire experiment.
    # It is shared by training-pair generation, DAS batch sampling,
    # and held-out pair generation.
    g = torch.Generator().manual_seed(seed)

    # ---------------------------------------------------------
    # Step 1: Generate random training pairs.
    # ---------------------------------------------------------

    training_pairs = []

    for name in variables:

        # Generate random base/source pairs for the current variable.
        pairs = make_pairs(
            data["train"],
            n_pairs,
            name,
            g,
            kind="random",
            algorithm=algorithm
        )

        training_pairs.append(pairs)

    # ---------------------------------------------------------
    # Step 2: Initialize and train the orthogonal rotation.
    # ---------------------------------------------------------

    # Determine the dimensionality of the model's hidden vector.
    # Only a single input is needed to obtain its output dimension.
    with torch.no_grad():
        d = model.hidden(data["train"][:1]).shape[1]

    # Initialize the learnable orthogonal rotation.
    rotation = Rotation(d, seed=seed)

    # Train the rotation using the generated training pairs.
    # The trained network itself remains frozen.
    losses = train_das(
        model,
        rotation,
        training_pairs,
        k,
        steps=steps,
        generator=g
    )

    # ---------------------------------------------------------
    # Step 3: Evaluate on held-out pairs.
    # ---------------------------------------------------------

    # Store IIA scores and the corresponding evaluation pairs.
    iia = {}
    evaluation_pairs = {}

    # Compute the trained rotation once for held-out evaluation.
    # No gradients are required during evaluation.
    with torch.no_grad():

        R = rotation()

        # Evaluate all three pair types in the specified order.
        for kind in ("random", "isolated", "contested"):

            # Initialize storage for the current pair type.
            iia[kind] = {}
            evaluation_pairs[kind] = []

            # Evaluate each causal variable in its original order.
            for i, name in enumerate(variables):

                # Generate held-out pairs for the current variable.
                pairs = make_pairs(
                    data["held_out"],
                    n_eval,
                    name,
                    g,
                    kind=kind,
                    algorithm=algorithm
                )

                # Store the evaluation pairs.
                evaluation_pairs[kind].append(pairs)

                # Determine the rotated coordinate slice
                # assigned to the current causal variable.
                lo = i * k
                hi = (i + 1) * k

                # Perform the rotated interchange intervention.
                logits = rotated_interchange(
                    model,
                    R,
                    pairs["base"],
                    pairs["source"],
                    lo,
                    hi
                )

                # Calculate the Interchange Intervention Accuracy.
                accuracy = interchange_accuracy(
                    logits,
                    pairs["label"]
                )

                # Store the accuracy as a Python float.
                iia[kind][name] = accuracy

    # ---------------------------------------------------------
    # Step 4: Return the complete experimental results.
    # ---------------------------------------------------------

    return {
        "rotation": rotation,
        "losses": losses,
        "iia": iia,
        "pairs": evaluation_pairs
    }

