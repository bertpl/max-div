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
    *,
    n: int,
    values: np.ndarray,
    k: int,
    p: np.ndarray,
    k_context: int,
    seed: int,
    eager: bool = False,
) -> None:
    """Assert that `choice_constrained` gives the same items and RNG state as `randint_constrained`.

    `randint_constrained` gets every item outside `values` as forbidden.
    """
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
        eager=eager,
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
        eager=eager,
        k_context=np.int32(k_context),
        i_forbidden=np.setdiff1d(np.arange(n, dtype=np.int32), values),
    )

    # --- assert -----------------------
    assert samples.tolist() == expected_samples.tolist()
    assert rng_state.tolist() == expected_rng_state.tolist()


@pytest.mark.parametrize("seed", list(range(50)))
@pytest.mark.parametrize("p_mode", ["uniform", "random", "some_zero", "all_zero", "all_nan"])
def test_choice_constrained_draws_the_same_items_as_randint_constrained(p_mode: str, seed: int):
    """On random problems, `choice_constrained` gives the same items and RNG state as `randint_constrained`."""
    # --- arrange ----------------------
    rng = np.random.default_rng(seed)
    n = int(rng.integers(320, 641))
    constraints = []
    for _ in range(rng.integers(1, 6)):
        # most constraints get at most 8 members, so that `choice_constrained` often visits only the members of unmet
        # constraints
        if rng.random() < 0.85:
            size = int(rng.integers(1, 9))
        else:
            size = int(rng.integers(9, n // 3))
        # some constraints take their items from the first 20 items, so that they overlap
        if size <= 8 and rng.random() < 0.5:
            n_eligible_items = 20
        else:
            n_eligible_items = n
        min_count = int(rng.integers(0, min(3, size) + 1))
        constraints.append(
            Constraint(
                int_set=rng.choice(n_eligible_items, size, replace=False).tolist(),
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
        "all_nan": np.full(values.size, np.nan, dtype=np.float32),
    }[p_mode]
    k = int(rng.integers(1, 7))

    # --- act / assert -----------------
    _assert_same_draws_as_randint_constrained(
        constraints,
        n=n,
        values=values,
        k=k,
        p=p,
        k_context=int(rng.choice([-1, k, k + 3])),
        seed=seed,
        eager=bool(rng.random() < 0.2),
    )


# 1 item, 7, is in both constraints, so that drawing it meets both of them
_UNMET_PAIR = [
    Constraint(int_set={3, 7}, min_count=1, max_count=1),
    Constraint(int_set={7, 9}, min_count=1, max_count=1),
]


@pytest.mark.parametrize(
    "constraints, excluded_items, k",
    [
        pytest.param([Constraint(int_set={3, 7, 9}, min_count=1, max_count=2)], [], 1, id="1-unmet-constraint"),
        pytest.param(
            [Constraint(int_set={3, 7, 9}, min_count=1, max_count=3)], [], 4, id="all-constraints-met-halfway"
        ),
        pytest.param([Constraint(int_set={3, 7, 9}, min_count=2, max_count=3)], [], 2, id="member-drawn-earlier"),
        pytest.param([Constraint(int_set={3, 7, 9}, min_count=1, max_count=1)], [3, 9], 1, id="members-not-in-values"),
        pytest.param([Constraint(int_set={3, 7, 9}, min_count=1, max_count=1)], [3, 7, 9], 1, id="no-member-in-values"),
        pytest.param(
            [Constraint(int_set={3, 7, 639}, min_count=1, max_count=1)], [639], 1, id="member-above-the-last-value"
        ),
        pytest.param(
            [
                Constraint(int_set={3, 7}, min_count=1, max_count=1),
                Constraint(int_set={7, 9}, min_count=0, max_count=0),
            ],
            [],
            1,
            id="member-in-full-constraint",
        ),
        pytest.param(
            [
                Constraint(int_set={3, 7}, min_count=1, max_count=1),
                Constraint(int_set={7, 9}, min_count=1, max_count=1),
            ],
            [],
            1,
            id="1-draw-for-2-unmet-constraints",
        ),
        pytest.param(
            [
                Constraint(int_set={3, 7}, min_count=1, max_count=2),
                Constraint(int_set={7, 9}, min_count=1, max_count=2),
            ],
            [],
            3,
            id="item-in-2-unmet-constraints",
        ),
        pytest.param([Constraint(int_set=range(20), min_count=1, max_count=1)], [], 1, id="exactly-n-over-32-members"),
        pytest.param(
            [Constraint(int_set=range(21), min_count=1, max_count=1)], [], 1, id="more-than-n-over-32-members"
        ),
    ],
)
def test_choice_constrained_draws_the_same_items_as_randint_constrained_in_each_case(
    constraints: list[Constraint], excluded_items: list[int], k: int
):
    """`choice_constrained` draws what `randint_constrained` draws, for each branch that a draw can take."""
    # --- arrange ----------------------
    n = 640
    values = np.setdiff1d(np.arange(n, dtype=np.int32), excluded_items).astype(np.int32)
    p = np.random.default_rng(1).random(values.size).astype(np.float32)

    # --- act / assert -----------------
    for seed in range(20):
        _assert_same_draws_as_randint_constrained(constraints, n=n, values=values, k=k, p=p, k_context=-1, seed=seed)


@pytest.mark.parametrize(
    "constraints, k, k_context, eager",
    [
        # with more draws to come, item 7 is not the only one that still allows both constraints to be met
        pytest.param(_UNMET_PAIR, 1, 2, False, id="k-context-above-k"),
        pytest.param(_UNMET_PAIR, 2, -1, True, id="eager"),
        # item 3 is also in a constraint without a minimum, which must not count as unmet
        pytest.param(
            [*_UNMET_PAIR, Constraint(int_set={3, 20}, min_count=0, max_count=2)],
            1,
            -1,
            False,
            id="member-in-met-constraint",
        ),
        # both draws must meet 2 constraints each, so the threshold depends on the draws that are left
        pytest.param(
            [
                *_UNMET_PAIR,
                Constraint(int_set={20, 21}, min_count=1, max_count=1),
                Constraint(int_set={21, 22}, min_count=1, max_count=1),
            ],
            2,
            -1,
            False,
            id="each-draw-must-meet-2-constraints",
        ),
        # item 20 is required and forbidden at once, so the draws switch to all items while 2 are left
        pytest.param(
            [
                *_UNMET_PAIR,
                Constraint(int_set={20, 21, 22}, min_count=2, max_count=3),
                Constraint(int_set={20}, min_count=1, max_count=1),
                Constraint(int_set={20, 30}, min_count=0, max_count=0),
            ],
            3,
            -1,
            False,
            id="constraints-cannot-all-be-met",
        ),
    ],
)
def test_choice_constrained_draws_the_same_items_for_each_number_of_remaining_draws(
    constraints: list[Constraint], k: int, k_context: int, eager: bool
):
    """The draws equal those of `randint_constrained`, however many draws are left to meet the constraints."""
    # --- arrange ----------------------
    n = 640
    values = np.arange(n, dtype=np.int32)
    p = np.random.default_rng(1).random(n).astype(np.float32)

    # --- act / assert -----------------
    for seed in range(50):
        _assert_same_draws_as_randint_constrained(
            constraints, n=n, values=values, k=k, p=p, k_context=k_context, seed=seed, eager=eager
        )


def test_choice_constrained_draws_the_same_items_when_the_members_have_tiny_probabilities():
    """The amount added to each probability follows from all of `p`, not only from the members' probabilities."""
    # --- arrange ----------------------
    n = 640
    p = np.ones(n, dtype=np.float32)
    p[[3, 7, 9]] = [0.0, 1e-13, 0.0]

    # --- act / assert -----------------
    for seed in range(50):
        _assert_same_draws_as_randint_constrained(
            [Constraint(int_set={3, 7, 9}, min_count=1, max_count=1)],
            n=n,
            values=np.arange(n, dtype=np.int32),
            k=1,
            p=p,
            k_context=-1,
            seed=seed,
        )
