from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from max_div._core.jit import lazy_njit
from max_div._core.solver._parameters import (
    AdaptiveSampler,
    ParameterSchedule,
    ParameterValueSource,
    _evaluate_schedules,
    _schedules_to_2d_numpy_array,
)
from max_div._core.solver._strategies._base import StrategyBase

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from max_div._core.solver._duration import Progress
    from max_div._core.solver._solver_state import SolverState

    from ._optim_guided_swaps import OptimGuidedSwaps
    from ._optim_random_swaps import OptimRandomSwaps
    from ._optim_smart_swaps import OptimSmartSwaps

ParamValueType = ParameterValueSource | float | int | np.float32 | np.int32 | bool


# ==================================================================================================
#  OptimizationStrategy
# ==================================================================================================
class OptimizationStrategy(StrategyBase, ABC):
    """Base class for strategies that iteratively improve a selection via swap operations.

    Use the factory methods (`random_swaps`, `guided_swaps`, `smart_swaps`)
    to create instances, or use solver presets which select appropriate strategies automatically.
    """

    # --------------------------------------------------------------------------
    #  Constructor / Configuration
    # --------------------------------------------------------------------------
    def __init__(
        self,
        name: str | None = None,
        dynamic_params: dict[str, ParamValueType] | None = None,
        ignore_infeasible_diversity_up_to_fraction: float = -1.0,
    ) -> None:
        """Initialize the optimization strategy.

        Args:
            name: optional name of the strategy; if omitted class name is used.
            dynamic_params: optional dictionary of parameters that are potentially adjusted each iteration.

                The values of this dictionary are triaged by type, with different action taken:

                ParameterSchedule       these parameters are updated each iteration based on a schedule,
                                        which essentially maps progress_fraction -> parameter value.

                AdaptiveSampler         these parameters are sampled from a distribution in each iteration,
                                        which is adapted based on success/failure of the resulting swaps.

                other (float, int, ...) these parameters are fixed for the duration of the strategy.

            ignore_infeasible_diversity_up_to_fraction: float between 0 and 1.  If provided, we compare solution
                scores using the flag 'ignore_infeasible_diversity' until the step has progressed up to this
                fraction.  This allows optimization strategies to focus on satisfying constraints first
                before trying to improve diversity.  Trying to improve diversity while still infeasible wrt
                constraints, can steer away the solution from more feasible regions of the search space,
                in case of hard-to-satisfy, overlapping constraints.

                           This parameter will influence how the instance field 'ignore_infeasible_diversity' is set.
                           When not provided it is always False; when provided it will start as True and will get set
                           to False at the appropriate time during optimization.

        """
        super().__init__(name)
        self.ignore_infeasible_diversity_up_to_fraction = ignore_infeasible_diversity_up_to_fraction
        self.ignore_infeasible_diversity = ignore_infeasible_diversity_up_to_fraction >= 0.0

        # --- initialize scheduled parameters ----
        #  --> first initialize as if we don't have any; potentially overridden by _configure_dynamic_params
        self.has_scheduled_params = False
        self.scheduled_params = []
        self.scheduled_param_configs = np.empty(0, dtype=np.float64)

        # --- adaptively sampled parameters ------
        #  --> first initialize as if we don't have any; potentially overridden by _configure_dynamic_params
        self.has_sampled_params = False
        self.sampled_params: dict[str, AdaptiveSampler] = {}

        # --- now actually configure them --------
        if dynamic_params:
            self._configure_dynamic_params(dynamic_params)

    def _configure_dynamic_params(self, dynamic_params: dict[str, ParamValueType]) -> None:
        """Internal method to configure dynamic parameters (scheduled and/or sampled).

        Args:
            dynamic_params: (dict) dictionary of dynamic parameters to configure.
        """
        # --- schedule parameters ----------------
        scheduled_parameters = {
            param_name: param_value
            for param_name, param_value in dynamic_params.items()
            if isinstance(param_value, ParameterSchedule)
        }
        if scheduled_parameters:
            self.has_scheduled_params = True
            self.scheduled_param_names = list(scheduled_parameters.keys())
            self.scheduled_param_configs = _schedules_to_2d_numpy_array(list(scheduled_parameters.values()))

        # --- sampled parameters -----------------
        sampled_parameters = {
            param_name: param_value
            for param_name, param_value in dynamic_params.items()
            if isinstance(param_value, AdaptiveSampler)
        }
        if sampled_parameters:
            self.has_sampled_params = True
            self.sampled_params = sampled_parameters

    @property
    def has_dynamic_params(self) -> bool:
        return self.has_scheduled_params or self.has_sampled_params

    def set_seed(self, seed: int | np.int64) -> None:
        """Reseed the strategy and its samplers, and reset the samplers' learned state.

        The solver calls this at the start of every solve, so a repeated `solve()` reproduces
        the first one: the strategy objects are reused across solves, so any state learned during
        one solve must not leak into the next.
        """
        super().set_seed(seed)
        for i_sampler, sampler in enumerate(self.sampled_params.values()):
            # reset each sampler with its own seed, offset by a multiple of a large prime
            sampler.reset(seed + (1_234_577 * i_sampler))

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    def perform_n_iterations(self, state: SolverState, n_iters: int, progress: Progress) -> None:
        """Perform n iterations of the optimization strategy, modifying the solver state in-place.

        Args:
            state: (SolverState) current solver state to be modified and used to extract properties
                of current state.
            n_iters: (int) number of iterations to perform; must not exceed `progress.est_n_iters_remaining`,
                so that the progress fraction of every iteration stays below 1.
            progress: (Progress) the step's progress, read right before these iterations; the i-th
                iteration, counted from 0, sees the progress fraction `progress.est_fraction_after(i)`.
        """
        # --- prep -------------------------------
        has_scheduled_params = self.has_scheduled_params
        has_sampled_params = self.has_sampled_params

        # --- main loop --------------------------
        for i_iter in range(n_iters):
            # the fraction is computed per iteration, not accumulated, so it does not depend on how the step splits its
            # iterations over calls to this method
            progress_frac = progress.est_fraction_after(i_iter)

            # --- update dynamic parameters ------
            if has_scheduled_params:
                param_values = _evaluate_schedules(self.scheduled_param_configs, progress_frac)
                for param_name, param_value in zip(self.scheduled_param_names, param_values):
                    setattr(self, param_name, param_value)
            if has_sampled_params:
                for param_name, sampler in self.sampled_params.items():
                    param_value = sampler.new_sample()
                    setattr(self, param_name, param_value)
            self.ignore_infeasible_diversity = progress_frac <= self.ignore_infeasible_diversity_up_to_fraction

            # --- execute iteration --------------
            success = self._perform_single_iteration(state, progress_frac)

            # --- inform samplers of success/failure ---
            if has_sampled_params:
                for sampler in self.sampled_params.values():
                    sampler.feedback(success)

    @abstractmethod
    def _perform_single_iteration(self, state: SolverState, progress_frac: float) -> bool:
        """Perform one iteration of the strategy, modifying the solver state in-place.

        The goal of each iteration is to try to reach a more optimal solution.

        Args:
            state: (SolverState) The current solver state.
            progress_frac: (float) Fraction in [0.0, 1.0] indicating current overall progress through total
                duration (iterations or time) configured for this SolverStep.
        """
        raise NotImplementedError

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    @staticmethod
    def initial_param_value(param: ParamValueType) -> float:
        """Helper method to get the initial value of a parameter that may be either dynamic or fixed.

        Intended for use inside constructors of child classes.

        Args:
            param: (ParamValueType) parameter to get initial value for

        Returns:
            (float) initial value of the parameter.
        """
        if isinstance(param, ParameterValueSource):
            return float(param.get_initial_value())  # float() since samplers may yield numpy scalars; cold path
        return float(param)

    # --------------------------------------------------------------------------
    #  Factory Methods
    # --------------------------------------------------------------------------
    @classmethod
    def random_swaps(cls) -> OptimRandomSwaps:
        """Baseline strategy: randomly removes and adds items, keeping swaps that improve the score."""
        from ._optim_random_swaps import OptimRandomSwaps

        return OptimRandomSwaps()

    @classmethod
    def guided_swaps(
        cls,
        min_swap_size: int = 1,
        max_swap_size: int = 1,
        swap_size_lambda: float | ParameterSchedule = 1.0,
        constraint_softness: float | ParameterSchedule = 0.0,
        p_add_constraint_aware: float | ParameterSchedule = 1.0,
        remove_selectivity_modifier: float | ParameterSchedule = 0.0,
        add_selectivity_modifier: float | ParameterSchedule = 0.0,
    ) -> OptimGuidedSwaps:
        """Contribution-guided swap strategy: biased towards removing low- and adding high-contribution items.

        Supports scheduled parameters for constraint softness and selectivity.
        """
        from ._optim_guided_swaps import OptimGuidedSwaps

        return OptimGuidedSwaps(
            min_swap_size=min_swap_size,
            max_swap_size=max_swap_size,
            swap_size_lambda=swap_size_lambda,
            constraint_softness=constraint_softness,
            p_add_constraint_aware=p_add_constraint_aware,
            remove_selectivity_modifier=remove_selectivity_modifier,
            add_selectivity_modifier=add_selectivity_modifier,
        )

    @classmethod
    def smart_swaps(
        cls,
        swap_size_max: int,
        nc_remove_max: int,
        nc_add_max: int,
        tau_learn: float = 100.0,
        ignore_infeasible_diversity_up_to_fraction: float = -1.0,
        cost_awareness: float = 0.0,
    ) -> OptimSmartSwaps:
        """Adaptive swap strategy that learns effective swap sizes and candidate selection strategies.

        Learning happens during optimization.  Used by the SMART and THOROUGH presets.
        """
        from ._optim_smart_swaps import OptimSmartSwaps

        return OptimSmartSwaps(
            swap_size_max=swap_size_max,
            nc_remove_max=nc_remove_max,
            nc_add_max=nc_add_max,
            tau_learn=tau_learn,
            ignore_infeasible_diversity_up_to_fraction=ignore_infeasible_diversity_up_to_fraction,
            cost_awareness=cost_awareness,
        )


# ==================================================================================================
#  Swap-Based Optimization Strategy base class
# ==================================================================================================
class SwapBasedOptimizationStrategy(OptimizationStrategy, ABC):
    """Base class for swap-based optimization strategies.

    In each iteration 'n' items are removed from the current selection and replaced by 'n' new items,
    but only if the swap improves the overall score.

    n is sampled from a truncated Poisson distribution with range [min_swap_size, max_swap_size] and lambda
    parameter swap_size_lambda, the latter of which can be set to a ParameterSchedule or a fixed value.

    Optionally constraint scores can be treated as soft constraints, in which case diversity score is mixed in with
    the constraint score to a certain degree.  This parameter can also be scheduled.

    Each iteration determines 2 candidate sets before the swap starts: the removal candidates, which are the selected
    items that it may remove, and the add candidates, which are the not-selected items that it may add.  Child classes
    need to implement the way in which...
      - n items are selected for removal from the removal candidates
      - n new items are selected for addition from the add candidates
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(
        self,
        name: str | None = None,
        constraint_softness: float | ParameterValueSource = 0.0,
        dynamic_params: dict[str, ParamValueType] | None = None,
        ignore_infeasible_diversity_up_to_fraction: float = -1.0,
    ) -> None:
        super().__init__(
            name=name,
            dynamic_params=(dynamic_params or {})
            | {
                "constraint_softness": constraint_softness,
            },
            ignore_infeasible_diversity_up_to_fraction=ignore_infeasible_diversity_up_to_fraction,
        )
        self.constraint_softness: float = self.initial_param_value(constraint_softness)
        self._success_rate_state = np.zeros(20, dtype=np.int64)  # buffer for last 10 success & 10 fail iters

    def set_seed(self, seed: int | np.int64) -> None:
        """Reseed the strategy and also clear the success-rate history, which is per-solve state too."""
        super().set_seed(seed)
        self._success_rate_state[:] = 0

    def get_success_rate(self) -> float:
        """Estimate the swap success rate of the strategy, based on recent history of successes and failures.

        Returns:
            (float) estimated success rate in range [0.0, 1.0].
        """
        return float(_estimate_success_rate(self._success_rate_state))

    # --------------------------------------------------------------------------
    #  Single Iteration
    # --------------------------------------------------------------------------
    def _perform_single_iteration(self, state: SolverState, progress_frac: float) -> bool:
        """Perform one iteration of the swap-based optimization strategy.

        Steps:
        - determine the removal candidates
        - if there are none -> make no swap and report a failure
        - otherwise -> perform 1 swap (see _perform_swap) and report whether it was kept
        """
        # --- init -------------------------------
        removal_candidates = self._removal_candidates(state)

        # --- swap -------------------------------
        if len(removal_candidates) == 0:
            # every selected item is required by a constraint, so there is nothing that a swap may remove
            success = False
        else:
            success = self._perform_swap(state, removal_candidates)

        # --- update fail/success history --------
        _update_success_rate_state(self._success_rate_state, success)

        # --- return success flag ----------------
        return success

    def _perform_swap(self, state: SolverState, removal_candidates: NDArray[np.int32]) -> bool:
        """Swap items between the selection and the add candidates; keep the swap only if the score does not drop.

        Steps:
        - determine the add candidates and the swap size n
        - remove n of the removal candidates from the current selection
        - add n of the add candidates to the current selection
        - if this swap lowered the score -> revert to the previous selection
        """
        # determine the add candidates now, before the swap changes the selection: they are the items that are not
        # selected before the removal, so an item that this swap removes is not added back in the same swap
        add_candidates = state.not_selected_index_array
        n_swap = np.int32(
            min(
                self._determine_swap_size(),
                len(removal_candidates),
                len(add_candidates),
            )
        )

        # --- the whole swap is provisional until it proves itself ---

        with state.savepoint() as swap:
            # score before
            score_before = state.score
            score_tuple_before = score_before.as_tuple(
                soft=self.constraint_softness,
                ignore_infeasible_diversity=self.ignore_infeasible_diversity,
            )

            # remove
            _ = self._remove_samples(state, n_swap, removal_candidates)

            # add
            _ = self._add_samples(state, n_swap, add_candidates)

            # evaluate
            score_after = state.score
            score_tuple_after = score_after.as_tuple(
                soft=self.constraint_softness,
                ignore_infeasible_diversity=self.ignore_infeasible_diversity,
            )

            # score improved or stayed equal -> keep the swap; otherwise the scope reverts it on exit
            # NOTE: for the sake of exploring the search space, swaps with equal score are not reverted.
            success = score_tuple_after >= score_tuple_before
            if success:
                swap.keep()

        return success

    def _removal_candidates(self, state: SolverState) -> NDArray[np.int32]:
        """Return the selected items that this iteration's swap may remove, ascending, as a fresh array.

        Which selected items are candidates depends on the selection and on the constraint softness:

        - **A constraint broken:** every selected item is a candidate, because the score comparison then ranks the
          constraint violations first, and a swap that removes a required item can still lower them, when the item
          that it adds fixes more broken constraints than the removal breaks.
        - **Softness above 0:** every selected item is a candidate, because the score comparison then weighs diversity
          against the constraints score and can accept a swap that breaks a constraint.
        - **Every constraint satisfied, softness 0:** the items that a constraint requires in every selection are
          left out. A swap cannot add back an item that it removes, so removing such an item leaves its constraint
          broken. The swap keeps the selection's size, and at softness 0 the score comparison then ranks a selection
          with a broken constraint below one without, whatever their diversity, so it rejects the swap.

        The array is a copy, because a strategy may change the selection while it removes, and the state's
        selected-index array is a view of the state's internal buffer, whose contents change whenever the
        selection changes.

        The array may be empty; `_perform_single_iteration` then makes no swap and reports a failure.
        """
        if self.constraint_softness == 0.0 and state.score.has_all_constraints_satisfied:
            return state.selected_not_required_index_array
        else:
            return state.selected_index_array.copy()

    # --------------------------------------------------------------------------
    #  Internal methods that can be overridden
    # --------------------------------------------------------------------------
    def _remove_samples(
        self, state: SolverState, n_to_remove: np.int32, candidate_samples: NDArray[np.int32]
    ) -> NDArray[np.int32]:
        """REMOVE n samples, all taken from `candidate_samples`, and return the indices of removed samples."""
        samples_to_remove = self._samples_to_be_removed(state, n_to_remove, candidate_samples)
        state.remove_many(samples_to_remove)
        return samples_to_remove

    def _add_samples(
        self, state: SolverState, n_to_add: np.int32, candidate_samples: NDArray[np.int32]
    ) -> NDArray[np.int32]:
        """ADD n samples and return the indices of added samples."""
        samples_to_add = self._samples_to_be_added(state, n_to_add, candidate_samples)
        state.add_many(samples_to_add)
        return samples_to_add

    # --------------------------------------------------------------------------
    #  Abstract methods
    # --------------------------------------------------------------------------
    @abstractmethod
    def _determine_swap_size(self) -> np.int32:
        """Determine the swap size n for the current iteration.

        Returns:
            (np.int32) swap size n.
        """
        raise NotImplementedError

    @abstractmethod
    def _samples_to_be_removed(
        self, state: SolverState, n_to_remove: np.int32, candidate_samples: NDArray[np.int32]
    ) -> NDArray[np.int32]:
        """Determine which n samples to remove from the current selection.

        NOTE: for reproducibility, any random sampling inside this method should use self.next_seed() method of the
              strategy to get a new seed.

        Args:
            state: (SolverState) current solver state, with # selected samples = k
            n_to_remove: (np.int32) number of samples to be removed  (swap size)
            candidate_samples: (1D np.int32 ndarray) the selected samples that may be removed, ascending; this
                method should NEVER return samples that are not in this array.

        Returns:
            (int32 ndarray) of shape (n,) with indices of samples to be REMOVED
        """
        raise NotImplementedError

    @abstractmethod
    def _samples_to_be_added(
        self, state: SolverState, n_to_add: np.int32, candidate_samples: NDArray[np.int32]
    ) -> NDArray[np.int32]:
        """Determine which n samples to add to the current selection, right after having removed n samples.

        The values returned should be indices present in state.not_selected_index_array.

        NOTE: for reproducibility, any random sampling inside this method should use self.next_seed() method of the
              strategy to get a new seed.

        Args:
            state: (SolverState) current solver state, with # selected samples = k-n_to_add
            n_to_add: (np.int32) number of samples to be added  (swap size)
            candidate_samples: (1D np.int32 ndarray) with candidate samples to choose from; this method should
                NEVER return samples that are not in this array.

        Returns:
            (int32 ndarray) of shape (n,) with indices of samples to be ADDED
        """
        raise NotImplementedError

    # --------------------------------------------------------------------------
    #  Debug info
    # --------------------------------------------------------------------------
    def get_debug_info(self) -> str:
        success_rate = self.get_success_rate()
        return f"scs={100 * success_rate:7.3f}%".ljust(100)


# ==================================================================================================
#  Helper classes
# ==================================================================================================
@lazy_njit("void(int64[:], boolean)", fastmath=True, inline="always", is_inline_only=False, cache=True)
def _update_success_rate_state(success_rate_state: NDArray[np.int64], success: bool) -> None:
    """Update success rate state in-place, based on provided success flag.

    Current iteration # is estimated based on values found in the state
    (current iter = max(success_rate_state) + 1).

    Args:
        success_rate_state: 2n-sized np.int64 array representing buffer of
            - n last success iters (in order)
            - n last fail iters (in order)
        success: (bool) True if latest iteration was a success, False otherwise.
    """
    n = int(success_rate_state.shape[0] // 2)
    it = max(success_rate_state[n - 1], success_rate_state[-1]) + 1
    if success:
        # shift success history to the left & add new iter at the end
        success_rate_state[0 : n - 1] = success_rate_state[1:n]
        success_rate_state[n - 1] = it
    else:
        # shift failure history to the left & add new iter at the end
        success_rate_state[n : 2 * n - 1] = success_rate_state[n + 1 : 2 * n]
        success_rate_state[2 * n - 1] = it


@lazy_njit("float64(int64[:])", fastmath=True, inline="always", is_inline_only=False, cache=True)
def _estimate_success_rate(success_rate_state: NDArray[np.int64]) -> np.float64:
    """Estimates the success rate based on the provided success rate state.

    success_rate is computed as:

        success_rate_proxy = 1/(current_iter - mean(success_rate_state[:n]))
        failure_rate_proxy = 1/(current_iter - mean(success_rate_state[n:]))

        success_rate = success_rate_proxy / (success_rate_proxy + failure_rate_proxy)

    Args:
        success_rate_state: 2n-sized np.int64 array representing buffer of
            - n last success iters (in order)
            - n last fail iters (in order)

    Returns:
        (float64) estimated success rate in range [0.0, 1.0]
    """
    n = int(success_rate_state.shape[0] // 2)
    it = max(success_rate_state[n - 1], success_rate_state[-1]) + 1
    success_rate_proxy = 1.0 / (it - np.mean(success_rate_state[0:n]))
    failure_rate_proxy = 1.0 / (it - np.mean(success_rate_state[n : 2 * n]))
    return success_rate_proxy / (success_rate_proxy + failure_rate_proxy)
