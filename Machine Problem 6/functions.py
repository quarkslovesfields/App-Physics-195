import numpy as np
import matplotlib.pyplot as plt

import numpy as np

def road(rho, L, v_max):
    N_cars = round(rho * L)

    # Distinct random cells, so no two cars can share a position
    positions = np.random.choice(L, size=N_cars, replace=False)

    # Integer speeds, uniform over {0, 1, ..., v_max}
    velocities = np.random.randint(0, v_max + 1, size=N_cars)

    # -1 marks an empty cell
    road = np.full(L, -1, dtype=int)
    road[positions] = velocities
    return road

def STEP_NASCH(road, v_max, p_brake, N_cars=None):

    L = len(road)
    new_road = np.full(L, -1, dtype=int)

    # Determine number of cars
    if N_cars is None:
        N_cars = np.count_nonzero(road >= 0)

    total_speed = 0

    for i in range(L):

        # Skip empty cells
        if road[i] == -1:
            continue

        # Find distance to the next car
        d = 0
        step = 1

        while road[(i + step) % L] == -1:
            d += 1
            step += 1

        # Current velocity
        v = road[i]

        # 1. Acceleration
        v = min(v + 1, v_max)

        # 2. Braking
        v = min(v, d)

        # 3. Random slowdown
        if np.random.random() < p_brake and v > 0:
            v -= 1

        # 4. Movement (periodic boundary)
        new_pos = (i + v) % L
        new_road[new_pos] = v

        # Accumulate speed
        total_speed += v

    # Calculate mean velocity
    mean_speed = total_speed / N_cars if N_cars > 0 else 0.0

    return new_road, mean_speed


def jam_cluster_sizes(road):
    """
    Return the sizes of contiguous clusters of stopped vehicles (v = 0).
    Handles periodic boundary conditions.
    """
    stopped = (road == 0)

    # No stopped vehicles
    if not np.any(stopped):
        return []

    # Every cell is occupied by a stopped vehicle
    if np.all(stopped):
        return [len(road)]

    # Find a cell that is NOT stopped.
    # Start counting immediately after it so that any cluster
    # crossing the periodic boundary is treated as one cluster.
    L = len(road)
    empty_index = np.where(~stopped)[0][0]

    ordered = np.roll(stopped, -(empty_index + 1))

    # Count consecutive True values
    sizes = []
    current_size = 0

    for is_stopped in ordered:
        if is_stopped:
            current_size += 1
        elif current_size > 0:
            sizes.append(current_size)
            current_size = 0

    if current_size > 0:
        sizes.append(current_size)

    return sizes

