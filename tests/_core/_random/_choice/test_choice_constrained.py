import numpy as np
import pytest

from max_div._core._random import P_UNIFORM, choice_constrained, new_rng_state, randint_constrained
from max_div._core._utils import deterministic_hash_int64
from max_div._core.constraints import Constraint, to_numpy_constraints, to_numpy_membership


def test_choice_constrained_argument_validation():
    # --- arrange ----------------------
    k = 5
    n = 100
    constraints = [
        Constraint(int_set={0, 1, 2, 3, 4}, min_count=2, max_count=3),
        Constraint(int_set={10, 11, 12, 13, 14}, min_count=1, max_count=3),
        Constraint(int_set={3, 4, 10, 11}, min_count=2, max_count=2),
    ]
    con_values, con_indices = to_numpy_constraints(constraints, n)
    con_membership = to_numpy_membership(con_indices, m=len(constraints), n=n)
    rng_state = new_rng_state(np.int64(42))
    values = np.array([0, 1, 2, 3, 4, 10, 11, 12, 13, 14], dtype=np.int32)
    p = P_UNIFORM

    # wrong values
    k_too_large = 20
    p_wrong_size = np.array([0.1, 0.9], dtype=np.float32)

    # --- act & assert -----------------
    with pytest.raises(ValueError):
        choice_constrained(
            n=np.int32(n),
            values=values,
            k=np.int32(k_too_large),
            p=p,
            rng_state=rng_state,
            con_values=con_values,
            con_indices=con_indices,
            con_membership=con_membership,
            eager=False,
            k_context=np.int32(-1),
        )

    with pytest.raises(ValueError):
        choice_constrained(
            n=np.int32(n),
            values=values,
            k=np.int32(k),
            p=p_wrong_size,
            rng_state=rng_state,
            con_values=con_values,
            con_indices=con_indices,
            con_membership=con_membership,
            eager=False,
            k_context=np.int32(-1),
        )


@pytest.mark.parametrize("k_context", [-1, 5, 8, 10])
@pytest.mark.parametrize("n", [15, 20, 50, 100, 200, 500, 1000])
@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("uniform", [False, True])
def test_choice_constrained_invariants(eager: bool, n: int, k_context: int, uniform: bool):
    # --- arrange ----------------------
    k = 5
    constraints = [
        Constraint(int_set={0, 1, 2, 3, 4}, min_count=2, max_count=3),
        Constraint(int_set={10, 11, 12, 13, 14}, min_count=1, max_count=3),
        Constraint(int_set={3, 4, 10, 11}, min_count=2, max_count=2),
    ]
    con_values, con_indices = to_numpy_constraints(constraints, n)
    con_membership = to_numpy_membership(con_indices, m=len(constraints), n=n)
    seed = deterministic_hash_int64((k_context, n, eager, uniform))
    rng_state = new_rng_state(np.int64(seed))

    values = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14] + [round(i) for i in np.linspace(14, n - 1, 10)]
    values = np.array(sorted(set(values)), dtype=np.int32)

    p = P_UNIFORM if uniform else np.array(np.random.random(values.size), dtype=np.float32)

    # copies to check for modification later
    p_before = p.copy()
    rng_state_before = rng_state.copy()

    # --- act --------------------------
    samples = choice_constrained(
        n=np.int32(n),
        values=values,
        k=np.int32(k),
        con_values=con_values,
        con_indices=con_indices,
        con_membership=con_membership,
        p=p,
        rng_state=rng_state,
        eager=eager,
        k_context=np.int32(k_context),
    )

    # --- assert -----------------------
    assert isinstance(samples, np.ndarray)
    assert samples.shape == (k,)
    assert samples.dtype == np.int32

    assert all(s in values for s in samples)
    assert len(samples) == len(set(samples))

    for con in constraints:
        count = sum(1 for s in samples if s in con.int_set)
        assert con.min_count <= count <= con.max_count

    assert np.array_equal(p, p_before), "p array was modified"
    assert not np.array_equal(rng_state, rng_state_before), "rng_state was not updated"


@pytest.mark.parametrize("seed", list(range(1, 100)))
def test_choice_constrained_p_adherence(seed: int):
    # --- arrange ----------------------
    n = 20
    k = 5
    constraints = [
        Constraint(int_set={0, 1, 2, 3, 4}, min_count=2, max_count=3),
        Constraint(int_set={10, 11, 12, 13, 14}, min_count=1, max_count=3),
        Constraint(int_set={3, 4, 10, 11}, min_count=2, max_count=2),
    ]
    con_values, con_indices = to_numpy_constraints(constraints, n)
    con_membership = to_numpy_membership(con_indices, m=len(constraints), n=n)
    rng_state = new_rng_state(np.int64(seed))
    values = np.array([0, 1, 2, 3, 4, 10, 11, 12, 13, 14], dtype=np.int32)
    p = np.array([1, 1, 1, 1, 1, 1, 1, 1e3, 1, 1], dtype=np.float32)  # very strongly favor value 12

    # --- act --------------------------
    samples = choice_constrained(
        n=np.int32(n),
        values=values,
        k=np.int32(k),
        con_values=con_values,
        con_indices=con_indices,
        con_membership=con_membership,
        p=p,
        rng_state=rng_state,
        eager=False,
        k_context=np.int32(-1),
    )

    # --- assert -----------------------
    assert np.int32(12) in samples


# ==================================================================================================
#  Members of unmet constraints
# ==================================================================================================
def _assert_same_draws_as_randint_constrained(
    constraints: list[Constraint],
    n: int,
    values: np.ndarray,
    k: int,
    p: np.ndarray,
    k_context: int,
    seed: int,
) -> None:
    """Assert that `choice_constrained` draws what `randint_constrained` draws when all other items are forbidden."""
    # --- arrange ----------------------
    con_values, con_indices = to_numpy_constraints(constraints, n)
    con_membership = to_numpy_membership(con_indices, m=len(constraints), n=n)
    if p.size == 0:
        p_full = P_UNIFORM
    else:
        p_full = np.zeros(n, dtype=np.float32)
        p_full[values] = p
    rng_state = new_rng_state(np.int64(seed))
    expected_rng_state = rng_state.copy()

    # --- act --------------------------
    samples = choice_constrained(
        n=np.int32(n),
        values=values,
        k=np.int32(k),
        p=p,
        rng_state=rng_state,
        con_values=con_values,
        con_indices=con_indices,
        con_membership=con_membership,
        eager=False,
        k_context=np.int32(k_context),
    )
    expected_samples = randint_constrained(
        n=np.int32(n),
        k=np.int32(k),
        con_values=con_values,
        con_indices=con_indices,
        con_membership=con_membership,
        rng_state=expected_rng_state,
        p=p_full,
        eager=False,
        k_context=np.int32(k_context),
        i_forbidden=np.setdiff1d(np.arange(n, dtype=np.int32), values),
    )

    # --- assert -----------------------
    assert samples.tolist() == expected_samples.tolist()
    assert rng_state.tolist() == expected_rng_state.tolist()


@pytest.mark.parametrize("seed", list(range(50)))
@pytest.mark.parametrize("p_mode", ["uniform", "random", "some_zero", "all_zero"])
def test_choice_constrained_draws_the_same_items_as_randint_constrained(p_mode: str, seed: int):
    """On random problems, drawing from members of unmet constraints gives the same items and random state."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(320, 641))
    constraints = []
    for _ in range(rng.integers(1, 6)):
        # at most 8 members for most constraints, so that the unmet ones often have at most n/32 members together
        size = int(rng.integers(1, 9)) if rng.random() < 0.85 else int(rng.integers(9, n // 3))
        # some constraints share a small range of items, so that they overlap
        item_range = 20 if (size <= 8 and rng.random() < 0.5) else n
        min_count = int(rng.integers(0, min(3, size) + 1))
        constraints.append(
            Constraint(
                int_set=rng.choice(item_range, size, replace=False).tolist(),
                min_count=min_count,
                max_count=min_count + int(rng.integers(0, 3)),
            )
        )
    values = np.sort(rng.choice(n, int(rng.integers(n // 2, n)), replace=False)).astype(np.int32)
    p = {
        "uniform": P_UNIFORM,
        "random": rng.random(values.size).astype(np.float32),
        "some_zero": (rng.random(values.size) * (rng.random(values.size) < 0.5)).astype(np.float32),
        "all_zero": np.zeros(values.size, dtype=np.float32),
    }[p_mode]
    k = int(rng.integers(1, 7))

    _assert_same_draws_as_randint_constrained(
        constraints, n=n, values=values, k=k, p=p, k_context=int(rng.choice([-1, k, k + 3])), seed=seed
    )


@pytest.mark.parametrize(
    "constraints, excluded_items, k",
    [
        pytest.param([Constraint({3, 7, 9}, 1, 2)], [], 1, id="1-unmet-constraint"),
        pytest.param([Constraint({3, 7, 9}, 1, 3)], [], 4, id="all-constraints-met-halfway"),
        pytest.param([Constraint({3, 7, 9}, 2, 3)], [], 2, id="member-drawn-earlier"),
        pytest.param([Constraint({3, 7, 9}, 1, 1)], [3, 9], 1, id="members-not-in-values"),
        pytest.param([Constraint({3, 7, 9}, 1, 1)], [3, 7, 9], 1, id="no-member-in-values"),
        pytest.param([Constraint({3, 7}, 1, 1), Constraint({7, 9}, 0, 0)], [], 1, id="member-in-full-constraint"),
        pytest.param([Constraint({3, 7}, 1, 1), Constraint({7, 9}, 1, 1)], [], 1, id="1-draw-for-2-unmet-constraints"),
        pytest.param([Constraint({3, 7}, 1, 2), Constraint({7, 9}, 1, 2)], [], 3, id="item-in-2-unmet-constraints"),
        pytest.param([Constraint(range(20), 1, 1)], [], 1, id="exactly-n-over-32-members"),
        pytest.param([Constraint(range(21), 1, 1)], [], 1, id="more-than-n-over-32-members"),
    ],
)
def test_choice_constrained_draws_the_same_items_in_each_case(
    constraints: list[Constraint], excluded_items: list[int], k: int
):
    """The draws match in each case that the member checks and the switch to all items tell apart."""
    n = 640
    values = np.setdiff1d(np.arange(n, dtype=np.int32), excluded_items).astype(np.int32)
    p = np.random.default_rng(1).random(values.size).astype(np.float32)

    for seed in range(20):
        _assert_same_draws_as_randint_constrained(constraints, n=n, values=values, k=k, p=p, k_context=-1, seed=seed)
