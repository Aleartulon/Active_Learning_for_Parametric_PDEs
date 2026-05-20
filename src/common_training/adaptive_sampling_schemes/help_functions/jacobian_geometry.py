import numpy as np
import h5py


def node_key(p, decimals: int = 6) -> tuple:
    # Canonical node-key encoding shared by Graph, Parameters_Graph, the
    # adaptive samplers, and the no-doubles check. Two precision pitfalls to
    # avoid:
    #  1) Parameters are stored as float32 on disk (see dataset_generation
    #     support_functions.py). An in-memory float64 proposal and the same
    #     value reloaded from disk land on opposite sides of the rounding
    #     boundary at `decimals` precision when the float32 representation is
    #     slightly off the float64 one — e.g. 0.0509375 → 0.050938 from
    #     float64 vs 0.050937 from the float32 round-trip 0.05093749985…
    #     We canonicalize via an explicit float32 cast so both paths produce
    #     the same key; otherwise _drop_existing_graph_nodes misses the match
    #     and the same parameter ends up in both training and validation.
    #  2) Even after canonicalizing, mixed float32/float64 arithmetic (e.g.
    #     adding axis-aligned float64 directions from np.eye in
    #     sample_parameters_from_direction to a float32 parameter) produces a
    #     float64 result whose hash differs from the float32 key — so we cast
    #     back to float64 before rounding to keep np.round behavior consistent.
    # 6 decimals keeps the rounding step (1e-6) above the float32 ULP at the
    # parameter magnitudes used here (~3e-7 around 2.6).
    return tuple(np.round(np.asarray(p, dtype=np.float32).astype(np.float64), decimals=decimals))


class Graph():

    def __init__(self, keys: np.ndarray, values:dict):
        self.nodes = {}
        self.parameter_dimension = len(keys[0])
        self.minima = np.min(keys, axis=0)
        self.maxima = np.max(keys, axis=0)
        scale = self.maxima - self.minima
        # Degenerate axes (constant parameter) collapse to a single point in
        # normalized space; keep them at 0 instead of dividing by zero.
        scale = np.where(scale == 0, 1.0, scale)
        self.scale = scale
        for count, p in enumerate(keys):
            normalized = (p - self.minima) / scale
            # Use the canonical node_key encoding so this graph's keys match
            # the Parameters_Graph training/validation_nodes convention and
            # the inline filters in sample_parameters_within_points /
            # sample_parameters_from_direction (see node_key for why float64
            # casting before the 8-decimal rounding is required).
            self.nodes[node_key(p)] = {
                'normalized': normalized,
                'jacobians': {name: values[name][count] for name in values.keys()},
            }
            
def get_parameters_to_be_sampled_based_on_training_gradients(use_jacobian_information):
    
    path_to_training_dataset = use_jacobian_information['path_to_training_data']
    number_of_validation_samples = use_jacobian_information['number_of_samples']
    maximum_angle = use_jacobian_information['maximum_angle']
    jacobian_diversity_tolerance = use_jacobian_information['jacobian_diversity_tolerance']
    sampling_percentage_within_points = use_jacobian_information['sampling_percentage_within_points']
    # Normalized-space distance beyond which we sample regardless of how
    # parallel the Jacobians look — a long gap with apparently low diversity
    # is more likely a coincidence than evidence the manifold is flat there.
    maximum_neighbour_distance = use_jacobian_information['maximum_neighbour_distance']
    
    

    with h5py.File(path_to_training_dataset, 'r') as f:
        jacobians = {key: f['jacobians'][key][:] for key in f['jacobians'].keys()}
        parameters = f['parameters'][:]
    graph = Graph(parameters, jacobians)

    parameters_to_be_sampled_between_points, parameters_to_be_sampled_from_direction, _ = get_critical_validation_points_from_jacobian(
        graph, maximum_angle, jacobian_diversity_tolerance, maximum_neighbour_distance,
    )
    
    within_points_to_be_sampled, from_direction_to_be_sampled = determine_number_of_points_to_be_sampled(parameters_to_be_sampled_between_points, parameters_to_be_sampled_from_direction, number_of_validation_samples, sampling_percentage_within_points)
    new_parameters_within_points = sample_parameters_within_points(graph.nodes, within_points_to_be_sampled, parameters_to_be_sampled_between_points)
    new_parameters_from_direction = sample_parameters_from_direction(graph.nodes, from_direction_to_be_sampled, parameters_to_be_sampled_from_direction, graph.minima, graph.maxima)

    parameters_to_be_sampled = np.asarray(new_parameters_within_points + new_parameters_from_direction)
    #drop duplicate rows: different (a,b) pairs can land on the same midpoint, and a midpoint
    #can also coincide with a from-direction proposal — solving for the same parameter twice is wasted budget.
    if parameters_to_be_sampled.ndim == 2 and parameters_to_be_sampled.shape[0] > 1:
        parameters_to_be_sampled = np.unique(parameters_to_be_sampled, axis=0)
        
    return parameters_to_be_sampled

def get_critical_validation_points_from_jacobian(graph:Graph, maximum_angle: float, jacobian_diversity_tolerance: float, maximum_neighbour_distance: float):
    parameters_to_be_sampled_between_points = [] #sample between neighbouring points.
    parameters_to_be_sampled_from_direction = {} #key is a point, value is the list of outward directions with no neighbour — a corner can have several.
    all_pair_diversities = [] #every (key, neighbour, max_div) regardless of threshold; consumed by diagnostic plots so the diversity landscape is visible even when no pair passes the threshold.
    seen_pairs = set()

    D = graph.parameter_dimension
    directions = np.vstack([np.eye(D), -np.eye(D)])
    # maximum_angle is configured in degrees; compute_all_directional_neighbours
    # operates on the cosine. Convert here so both callers (this scheme and
    # get_parameters_to_be_sampled_based_on_training_gradients) pass degrees.
    cos_theta_max = np.cos(np.deg2rad(maximum_angle))
    keys, neighbour_idx, neighbour_dist = compute_all_directional_neighbours(graph.nodes, cos_theta_max)

    for i, key in enumerate(keys):
        normalized = graph.nodes[key]['normalized']
        #aggregate per-pair across all axis-directions for this i, then emit one entry per pair.
        pair_max_diversity = {}      # neighbour_key → max diversity across all D parameter axes
        pair_far_neighbour = {}      # neighbour_key → True if any connecting axis exceeds maximum_neighbour_distance
        for col in range(2 * D):
            j = neighbour_idx[i, col]
            axis = col % D
            if j < 0:
                # A point on the training-set boundary along this axis can
                # never have a neighbour in the outward direction; skip
                # rather than asking to sample outside the domain.
                on_upper_edge = col < D and np.isclose(normalized[axis], 1.0)
                on_lower_edge = col >= D and np.isclose(normalized[axis], 0.0)
                if on_upper_edge or on_lower_edge:
                    continue
                parameters_to_be_sampled_from_direction.setdefault(key, []).append(directions[col])
                continue
            neighbour_key = keys[j]
            pair_key = frozenset((key, neighbour_key))
            if pair_key in seen_pairs:
                continue
            far = neighbour_dist[i, col] > maximum_neighbour_distance
            if neighbour_key in pair_max_diversity:
                # Pair already scored from another col in this i; only the far flag
                # needs OR-merging across the axes that connect to this neighbour.
                pair_far_neighbour[neighbour_key] = pair_far_neighbour[neighbour_key] or far
                continue
            # Score the pair across ALL D parameter axes, not just the cone axis
            # that found this neighbour: the manifold may rotate along axes other
            # than the connecting one, and a midpoint sample resolves that too (although that is not the axe of major change).
            diversity = max(
                compute_jacobian_diversity(graph.nodes[key], graph.nodes[neighbour_key], d)
                for d in range(D)
            )
            pair_max_diversity[neighbour_key] = diversity
            pair_far_neighbour[neighbour_key] = far
        # Emit at most one entry per pair, ranked later by the max diversity across all D axes.
        # Sample if the Jacobian rotates meaningfully along ANY parameter axis between the
        # endpoints OR the gap itself is large enough that low apparent diversity isn't trustworthy.
        for neighbour_key, max_div in pair_max_diversity.items():
            seen_pairs.add(frozenset((key, neighbour_key)))
            all_pair_diversities.append([key, neighbour_key, max_div])
            if max_div > jacobian_diversity_tolerance or pair_far_neighbour[neighbour_key]:
                parameters_to_be_sampled_between_points.append([key, neighbour_key, max_div])

    return parameters_to_be_sampled_between_points, parameters_to_be_sampled_from_direction, all_pair_diversities

def compute_all_directional_neighbours(nodes: dict, cos_theta_max: float):
    """Batched directional-neighbour search in normalized parameter space.

    For every node and every axis-aligned direction (+e_k then -e_k for
    k = 0..D-1), find the nearest node within the cone of half-angle
    arccos(cos_theta_max).

    Returns
    -------
    keys : list[tuple]
        Node keys in the iteration order used for the table rows/columns.
    neighbour_idx : np.ndarray, shape (N, 2D), int
        Index into ``keys`` of the chosen neighbour, or -1 if none. Columns
        0..D-1 correspond to +e_k, columns D..2D-1 to -e_k.
    dist : np.ndarray, shape (N, 2D), float
        Normalized-space distance to the chosen neighbour (np.inf if none).
    """
    keys = list(nodes.keys())
    coords = np.stack([nodes[k]['normalized'] for k in keys])    # (N, D)
    N, D = coords.shape

    delta = coords[None, :, :] - coords[:, None, :]              # (N, N, D)
    pair_dist = np.linalg.norm(delta, axis=-1)                   # (N, N)
    np.fill_diagonal(pair_dist, np.inf)                          # exclude self

    # Direction is axis-aligned, so the dot product collapses to a single
    # component of delta. Avoid 0/0 by suppressing the warning and treating
    # any non-finite cosine as "not in cone".
    with np.errstate(invalid='ignore', divide='ignore'):
        cos_axes = delta / pair_dist[..., None]                  # (N, N, D)
    cos_axes = np.where(np.isfinite(cos_axes), cos_axes, -np.inf)

    neighbour_idx = np.full((N, 2 * D), -1, dtype=np.int64)
    out_dist = np.full((N, 2 * D), np.inf)
    for k in range(D):
        for sign_idx, sign in enumerate((1.0, -1.0)):
            cos_theta = sign * cos_axes[..., k]                  # (N, N)
            valid = cos_theta >= cos_theta_max
            masked = np.where(valid, pair_dist, np.inf)
            best = np.argmin(masked, axis=1)
            chosen = masked[np.arange(N), best]
            has_any = np.isfinite(chosen)
            col = k + sign_idx * D
            neighbour_idx[has_any, col] = best[has_any]
            out_dist[has_any, col] = chosen[has_any]
    return keys, neighbour_idx, out_dist

def compute_jacobian_diversity(node1:dict, node2:dict, which_direction:int, drop_initial_condition:bool =None):
    # Cosine-style diversity: invariant to per-axis parameter rescaling and
    # to overall field magnitude — measures how much the Jacobian direction
    # rotates between the two neighbouring parameter points.
    list_diversity = []
    for field_name in node1['jacobians']:
        if drop_initial_condition is not None:
            d1 = node1['jacobians'][field_name][which_direction][1:,:].ravel()
        else:
            d1 = node1['jacobians'][field_name][which_direction].ravel()
        d2 = node2['jacobians'][field_name][which_direction].ravel()
        n1 = np.linalg.norm(d1)
        n2 = np.linalg.norm(d2)
        if n1 == 0 or n2 == 0:
            list_diversity.append(0.0)
            continue
        list_diversity.append(1 - np.abs(d1 @ d2) / (n1 * n2))

    return np.max(list_diversity)   #if multiple fields, sample even if only just one field is varying a lot


def determine_number_of_points_to_be_sampled(parameters_to_be_sampled_between_points:list, parameters_to_be_sampled_from_direction :dict, number_of_validation_samples:int, sampling_percentage_within_points:float):
    length_within_points = len(parameters_to_be_sampled_between_points)
    length_from_direction = sum(len(v) for v in parameters_to_be_sampled_from_direction.values())

    within_points_to_be_sampled = round(number_of_validation_samples * sampling_percentage_within_points)
    from_direction_to_be_sampled = number_of_validation_samples - within_points_to_be_sampled

    if length_within_points < within_points_to_be_sampled:
        diff = within_points_to_be_sampled - length_within_points
        within_points_to_be_sampled = length_within_points
        from_direction_to_be_sampled = min(length_from_direction, from_direction_to_be_sampled + diff)
    if length_from_direction < from_direction_to_be_sampled:
        diff = from_direction_to_be_sampled - length_from_direction
        from_direction_to_be_sampled = length_from_direction
        within_points_to_be_sampled = min(length_within_points, within_points_to_be_sampled + diff)
    return within_points_to_be_sampled, from_direction_to_be_sampled
        
def sample_parameters_within_points(existing_nodes: list, to_be_sampled:int, parameters_to_be_sampled_between_points:list):
    new_parameters_within_points = []
    # Highest-diversity pairs first so a smaller budget targets the regions
    # where the manifold rotates the most.
    
    parameters_to_be_sampled_between_points = sorted(
        parameters_to_be_sampled_between_points, key=lambda entry: entry[2], reverse=True,
    )
    for entry in parameters_to_be_sampled_between_points:
        if len(new_parameters_within_points) >= to_be_sampled:
            break
        a_point = np.asarray(entry[0])
        b_point = np.asarray(entry[1])

        m_point = a_point + (b_point-a_point)/2
        # Use the canonical key encoding so the lookup hits regardless of
        # whether m_point came out as float32 or float64.
        if node_key(m_point) in existing_nodes:
            continue
        new_parameters_within_points.append(m_point)

    return new_parameters_within_points
    
def sample_parameters_from_direction(existing_nodes: list, to_be_sampled:int, parameters_to_be_sampled_from_direction:dict, minima:np.array, maxima:np.array):
    #given a point and a direction, sample a new point half-way that point and the edge. It is assumed that the direction
    #is zeroes eerywhere beside one point
    new_parameters_from_direction = []
    pairs = [(key, direction)
             for key, directions in parameters_to_be_sampled_from_direction.items()
             for direction in directions]
    rng = np.random.default_rng()
    rng.shuffle(pairs)
    for key, direction in pairs:
        if len(new_parameters_from_direction) >= to_be_sampled:
            break
        index_edge = np.where(direction!= 0)[0]
        sign = np.sign(direction[index_edge])
        edge = np.zeros_like(direction)
        edge[index_edge] = maxima[index_edge] if sign > 0 else minima[index_edge]
        distance_from_point_to_edge = np.abs(edge - key)
        new_point = key + direction * distance_from_point_to_edge/2
        # Canonical key encoding: direction comes from np.eye (float64), so
        # new_point ends up float64 even though `key` is float32 — this is
        # exactly the dtype-mismatch case node_key was introduced for.
        if node_key(new_point) in existing_nodes:
            continue
        new_parameters_from_direction.append(new_point)

    return new_parameters_from_direction

def compute_closest_neigbour_in_a_given_direction(node:list, potential_neighbours:list, direction:np.array, cone_angle: float, maxima: np.array, minima:np.array):

    distances = 1e10
    neighbour = None
    node_normalized = (node - minima) / (maxima - minima)
    direction_norm = np.linalg.norm(direction)
    #cone_angle is the half-angle in degrees; convert once to its cosine for the in-cone test.
    cone_cos = np.cos(np.deg2rad(cone_angle))

    for candidate in potential_neighbours:
        if np.array_equal(candidate, node):
            continue
        candidate_normalized = (candidate - minima) / (maxima - minima)
        displacement = candidate_normalized - node_normalized
        d = np.linalg.norm(displacement)
        if d == 0:
            continue

        cos_theta = (displacement @ direction) / (d * direction_norm)

        if cos_theta > cone_cos and d < distances:
            distances = d
            neighbour = candidate

    return neighbour