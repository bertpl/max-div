"""A distance storage plan decides, before a solve starts, how each distance of the solve is stored.

A problem declares its diversity objectives over distance specs that all name the user's data
matrix, `USER_MATRIX_ID`: the problem's vectors, or the distances that it was given.
`DistanceStoragePlan.decide` turns those declared objectives into a plan:

- the resolved objectives, whose distance specs each name the data matrix that their distance
  store reads: the user's data matrix, a full distance matrix computed from the vectors, a 16-bit
  copy of the user's distances, or the vectors preprocessed for a metric;
- the producer of every data matrix that a resolved spec reads, by matrix id;
- the storage type of each distance store, which the solution reports.

Equal distance specs, such as specs over metrics that compare equal, get 1 distance store, so a
solve computes their distances once.

The plan produces no data matrix itself: an `InProcessDataMatrixReader`, or a
`SharedMemoryDataMatrixPublisher` for a parallel solve, runs the producers when the solve starts.
"""

import itertools
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from max_div._core._warnings import DistanceStorageWarning, warn_at_first_frame_outside_max_div
from max_div._core.metrics import DiversityObjective
from max_div._core.metrics._distance import (
    DistanceSpec,
    FullMatrixDistanceSpec,
    VectorDistanceSpec,
    compute_full_matrix,
    compute_full_matrix_16bit,
    convert_condensed_float32_to_full_uint16,
    convert_full_float32_to_full_uint16,
)

from .data_matrix_producer import (
    AdoptingDataMatrixProducer,
    Computing16BitDataMatrixProducer,
    ComputingDataMatrixProducer,
    DataMatrixProducer,
    ExpandingDataMatrixProducer,
)
from .memory_budget import AUTO_MEMORY_FRACTION, WARNING_MEMORY_FRACTION, data_matrix_bytes
from .storage import DistanceStorageType, DistanceStorageTypes

# The user's data matrix, the vectors or the given distances of a problem, has this matrix id.
USER_MATRIX_ID = 0


# ==================================================================================================
#  DistanceStoragePlan
# ==================================================================================================
@dataclass(frozen=True)
class DistanceStoragePlan:
    """A distance storage plan holds a solve's resolved objectives and the producers of their data matrices."""

    # The primary objective comes first, then the tie-breakers; each distance spec names the data
    # matrix that its distance store reads.
    diversity_objectives: list[DiversityObjective]
    # Every data matrix that a distance spec of `diversity_objectives` reads has its producer here, by matrix id.
    data_matrix_producers: dict[int, DataMatrixProducer]
    # Each distinct distance spec has its label and storage type here, in the order in which the specs
    # first appear across the objectives, starting with the primary objective.
    distance_storage: DistanceStorageTypes

    def __post_init__(self) -> None:
        """Reject an objective with a vector distance spec whose data matrix is not marked as preprocessed.

        Raises:
            ValueError: If the data matrix of an objective's vector distance spec is not marked as
                preprocessed: no distance store can be built over it.
        """
        for objective in self.diversity_objectives:
            for spec in objective.distinct_distance_specs():
                if isinstance(spec, VectorDistanceSpec) and not spec.is_matrix_preprocessed:
                    raise ValueError(f"A distance storage plan holds only resolved distance specs; got {spec!r}.")

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    @staticmethod
    def _decide_storage_types(
        declared_specs: Sequence[DistanceSpec],
        user_matrix_shape: tuple[int, ...],
        storage_type: DistanceStorageType,
        total_memory_bytes: int | None,
    ) -> list[DistanceStorageType]:
        """Return the storage type of each declared spec, choosing full matrix or lazy for each vector spec under AUTO.

        An explicit choice applies to every vector spec.

        A full-matrix spec reads distances that exist already, so it is stored as a 32-bit full matrix,
        unless the user explicitly chose the 16-bit storage type, which applies to every spec.

        The distances of a vector spec are computed from the vectors and never seen by the
        user, so under AUTO:

        - as many vector specs as fit in `AUTO_MEMORY_FRACTION` of the total RAM get a full matrix,
          and the others compute their distances on demand;
        - a full matrix is faster to read than any distance is to compute, so the full matrices go
          to the specs whose distances are most expensive to compute
          (`DistanceMetric.estimated_lazy_cost_ns`), and among equal estimates to the spec that comes
          earlier in `declared_specs`;
        - when the total RAM is unknown, every vector spec is lazy, because a lazy store allocates no
          full matrix that could exceed RAM.

        Raises:
            ValueError: For the LAZY storage type when no objective reads a vector distance spec (a
                distance-input problem), which leaves no vectors to compute distances from.
        """
        vector_spec_by_index = {
            i: spec for i, spec in enumerate(declared_specs) if isinstance(spec, VectorDistanceSpec)
        }
        if storage_type == DistanceStorageType.LAZY and not vector_spec_by_index:
            raise ValueError(
                "Lazy distance storage computes distances from vectors, which a distance-input "
                "problem does not have; choose FULL_MATRIX, or construct the problem from vectors."
            )

        if storage_type == DistanceStorageType.FULL_MATRIX_16BIT:
            return [storage_type] * len(declared_specs)

        # --- how many get a full matrix ---------
        if storage_type == DistanceStorageType.FULL_MATRIX:
            n_full_matrices = len(vector_spec_by_index)
        elif storage_type == DistanceStorageType.AUTO and total_memory_bytes is not None:
            budget_bytes = total_memory_bytes * AUTO_MEMORY_FRACTION
            n = user_matrix_shape[0]
            n_full_matrices = int(budget_bytes // data_matrix_bytes((n, n), np.float32))
        else:
            n_full_matrices = 0

        # --- which ones -------------------------
        costs = {
            i: spec.metric.estimated_lazy_cost_ns(user_matrix_shape[1]) for i, spec in vector_spec_by_index.items()
        }
        # sorted() is stable, so among equal estimates the spec earlier in `declared_specs` comes first
        full_matrix_indices = set(sorted(vector_spec_by_index, key=lambda i: -costs[i])[:n_full_matrices])
        lazy_indices = set(vector_spec_by_index) - full_matrix_indices
        return [
            DistanceStorageType.LAZY if i in lazy_indices else DistanceStorageType.FULL_MATRIX
            for i in range(len(declared_specs))
        ]

    @staticmethod
    def _build_producer_of_16bit_user_distances(
        user_data_matrix_producer: DataMatrixProducer, are_adopted_arrays_copied: bool
    ) -> DataMatrixProducer:
        """Return the producer of a 16-bit copy of the distances that the user supplied.

        Raises:
            ValueError: If the solve would read the user's own matrix without copying it, so that a 16-bit copy
                would add memory.
            TypeError: If the producer holds no distances that the user supplied.
        """
        if user_data_matrix_producer.bytes_to_allocate(are_adopted_arrays_copied) == 0:
            raise ValueError(
                "16-bit storage would not save memory here, because a single solve reads your distance matrix without "
                "copying it; choose FULL_MATRIX or AUTO."
            )
        if isinstance(user_data_matrix_producer, AdoptingDataMatrixProducer):
            convert = partial(convert_full_float32_to_full_uint16, user_data_matrix_producer.array)
        elif isinstance(user_data_matrix_producer, ExpandingDataMatrixProducer):
            convert = partial(
                convert_condensed_float32_to_full_uint16,
                user_data_matrix_producer.condensed,
                n=user_data_matrix_producer.n,
            )
        else:
            raise TypeError(
                "16-bit storage can only convert distances that the user supplied; got a matrix from "
                f"{user_data_matrix_producer!r}."
            )
        return Computing16BitDataMatrixProducer(user_data_matrix_producer.shape, lambda buffer: convert(out=buffer))

    @staticmethod
    def _check_fits_physical_memory(
        bytes_by_storage_type: Mapping[DistanceStorageType, int],
        total_memory_bytes: int | None,
        is_lazy_available: bool,
    ) -> None:
        """Raise when a solve's data matrices cannot fit in physical RAM, and warn when they take most of it.

        The warning appears when the solve allocates full matrices, and its data matrices together take at
        least `WARNING_MEMORY_FRACTION` of the RAM.

        Both messages name the storage types that need less memory: 16-bit full matrices in place of 32-bit
        ones, where that is enough to fit, and lazy storage for a problem with vectors.

        Args:
            bytes_by_storage_type: the bytes that the solve will allocate for the data matrices of each storage type.
            total_memory_bytes: the total physical RAM of the machine, or None when it is unknown; None
                skips the check.
            is_lazy_available: whether the problem has vectors, so that lazy storage is possible.

        Raises:
            ValueError: If the data matrices take more than the total physical RAM.
        """
        if total_memory_bytes is None:
            return

        bytes_needed = sum(bytes_by_storage_type.values())
        bytes_of_32bit_matrices = bytes_by_storage_type.get(DistanceStorageType.FULL_MATRIX, 0)
        bytes_of_16bit_matrices = bytes_by_storage_type.get(DistanceStorageType.FULL_MATRIX_16BIT, 0)
        is_full_matrix_allocated = bytes_of_32bit_matrices + bytes_of_16bit_matrices > 0

        # --- storage types with less memory -----
        alternatives = []
        bytes_needed_with_16bit_matrices = bytes_needed - bytes_of_32bit_matrices // 2
        if bytes_of_32bit_matrices > 0 and bytes_needed_with_16bit_matrices <= total_memory_bytes:
            alternatives.append("DistanceStorageType.FULL_MATRIX_16BIT (half the memory, 0.025% precision)")
        if is_lazy_available:
            alternatives.append("DistanceStorageType.LAZY (no O(n²) memory)")

        # --- error or warning -------------------
        if bytes_needed > total_memory_bytes:
            if alternatives:
                options = f"{', '.join(['a smaller problem', *alternatives[:-1]])} or {alternatives[-1]}"
            else:
                options = "a smaller problem"
            raise ValueError(
                f"Distance storage needs ~{bytes_needed / 2**30:.1f} GiB, but this machine "
                f"has {total_memory_bytes / 2**30:.1f} GiB of physical memory; choose {options}."
            )
        elif is_full_matrix_allocated and bytes_needed >= total_memory_bytes * WARNING_MEMORY_FRACTION:
            message = (
                f"The distance matrices take ~{bytes_needed / 2**30:.1f} GiB, "
                f"{bytes_needed / total_memory_bytes:.0%} of this machine's {total_memory_bytes / 2**30:.1f} GiB of "
                "physical memory. The solve may become much slower if the operating system runs short of memory."
            )
            if alternatives:
                message += f" Alternatives: {' or '.join(alternatives)}."
            warn_at_first_frame_outside_max_div(message, DistanceStorageWarning)

    # --------------------------------------------------------------------------
    #  Factory methods
    # --------------------------------------------------------------------------
    @classmethod
    def decide(
        cls,
        declared_objectives: Sequence[DiversityObjective],
        user_data_matrix_producer: DataMatrixProducer,
        storage_type: DistanceStorageType,
        total_memory_bytes: int | None,
        are_adopted_arrays_copied: bool,
    ) -> "DistanceStoragePlan":
        """Decide how each distance of the declared objectives is stored, and return the plan.

        The solve has one distance store per distinct distance spec of the objectives; store order is the
        order in which the specs first appear, starting with the primary objective.

        In that order, each spec gets a storage type and is then replaced by a resolved spec that names
        the data matrix that its store reads. Processing the specs in store order makes the matrix ids
        of the data matrices that the plan adds deterministic. A spec is resolved as follows:

        - a full-matrix spec stays as it is, or reads a new 16-bit copy of the user's distances under
          the 16-bit storage type;
        - a vector spec stored as a full matrix, with 32 or 16 bits per distance, becomes a full-matrix
          spec over a new data matrix, computed from the vectors;
        - a lazy vector spec over a metric that preprocesses gets a new data matrix holding the
          preprocessed vectors;
        - any other lazy vector spec reads the user's vectors as they are.

        Last, the plan drops every data matrix that no resolved spec reads, checks that the remaining
        data matrices fit in physical memory, and warns when a solve with full matrices needs at least
        `WARNING_MEMORY_FRACTION` of that memory.

        Args:
            declared_objectives: the primary objective first, then the tie-breakers, as the problem
                declares them: each distance spec names the user's data matrix, and no vector
                distance spec is preprocessed.
            user_data_matrix_producer: the producer of the user's data matrix, `USER_MATRIX_ID`; for a
                vector problem, an `AdoptingDataMatrixProducer` of the vectors.
            storage_type: the user's choice of storage type, possibly AUTO.
            total_memory_bytes: the total physical RAM of the machine, or None when it is unknown.
            are_adopted_arrays_copied: whether the data matrices are produced through an allocator
                that copies the arrays that already exist, such as the user's vectors, as a parallel
                solve's shared memory does; the check that the data matrices fit in physical memory
                then counts those copies.

        Raises:
            ValueError: In 3 cases:

                - the storage type is LAZY, and no objective reads a vector distance spec (a distance-input
                  problem);
                - the storage type is 16-bit, and the solve would read the user's own distance matrix without
                  copying it;
                - the data matrices cannot fit in physical memory at all.

            TypeError: If the data matrix of a vector distance spec does not come from an
                `AdoptingDataMatrixProducer`, which holds the vectors that the plan computes the derived
                data matrices from.
        """
        # --- storage type per distinct spec -----
        declared_specs = tuple(
            dict.fromkeys(spec for objective in declared_objectives for spec in objective.distinct_distance_specs())
        )
        storage_types = cls._decide_storage_types(
            declared_specs, user_data_matrix_producer.shape, storage_type, total_memory_bytes
        )

        # --- resolve each spec ------------------
        producers: dict[int, DataMatrixProducer] = {USER_MATRIX_ID: user_data_matrix_producer}
        derived_matrix_ids = itertools.count(USER_MATRIX_ID + 1)
        resolved_spec_by_declared_spec: dict[DistanceSpec, DistanceSpec] = {}
        for spec, spec_storage_type in zip(declared_specs, storage_types, strict=True):
            if isinstance(spec, VectorDistanceSpec):
                vectors_producer = producers[spec.matrix_id]
                if not isinstance(vectors_producer, AdoptingDataMatrixProducer):
                    raise TypeError(
                        "A vector distance spec reads existing vectors; its data matrix comes from "
                        f"{vectors_producer!r}."
                    )
                vectors = vectors_producer.array
                n, n_dims = vectors.shape
                if spec_storage_type != DistanceStorageType.LAZY:
                    matrix_id = next(derived_matrix_ids)
                    if spec_storage_type == DistanceStorageType.FULL_MATRIX_16BIT:
                        producers[matrix_id] = Computing16BitDataMatrixProducer(
                            (n, n), partial(compute_full_matrix_16bit, vectors, spec.metric)
                        )
                    else:
                        producers[matrix_id] = ComputingDataMatrixProducer(
                            (n, n), partial(compute_full_matrix, vectors, spec.metric)
                        )
                    resolved_spec_by_declared_spec[spec] = FullMatrixDistanceSpec(matrix_id=matrix_id, label=spec.label)
                elif spec.metric.needs_preprocessed_vectors:
                    matrix_id = next(derived_matrix_ids)
                    producers[matrix_id] = ComputingDataMatrixProducer(
                        (n, spec.metric.preprocessed_n_dims(n_dims)), partial(spec.metric.preprocess_into, vectors)
                    )
                    resolved_spec_by_declared_spec[spec] = VectorDistanceSpec(
                        matrix_id=matrix_id, metric=spec.metric, is_matrix_preprocessed=True
                    )
                else:
                    # the metric reads the user's vectors as they are, so they already are its preprocessed vectors
                    resolved_spec_by_declared_spec[spec] = replace(spec, is_matrix_preprocessed=True)
            elif spec_storage_type == DistanceStorageType.FULL_MATRIX_16BIT:
                matrix_id = next(derived_matrix_ids)
                producers[matrix_id] = cls._build_producer_of_16bit_user_distances(
                    producers[spec.matrix_id], are_adopted_arrays_copied
                )
                resolved_spec_by_declared_spec[spec] = replace(spec, matrix_id=matrix_id)
            else:
                resolved_spec_by_declared_spec[spec] = spec
        resolved_specs = resolved_spec_by_declared_spec.values()

        # --- keep the referenced data matrices --
        referenced_matrix_ids = {spec.matrix_id for spec in resolved_specs}
        data_matrix_producers = {
            matrix_id: producer for matrix_id, producer in producers.items() if matrix_id in referenced_matrix_ids
        }

        # --- check that they fit in memory ------
        # several lazy specs can read the same vectors, whose bytes count once
        storage_type_by_matrix_id = {
            spec.matrix_id: spec_storage_type
            for spec, spec_storage_type in zip(resolved_specs, storage_types, strict=True)
        }
        bytes_by_storage_type: dict[DistanceStorageType, int] = defaultdict(int)
        for matrix_id, producer in data_matrix_producers.items():
            n_bytes = producer.bytes_to_allocate(are_adopted_arrays_copied)
            bytes_by_storage_type[storage_type_by_matrix_id[matrix_id]] += n_bytes
        cls._check_fits_physical_memory(
            bytes_by_storage_type,
            total_memory_bytes,
            is_lazy_available=any(isinstance(spec, VectorDistanceSpec) for spec in declared_specs),
        )

        return cls(
            diversity_objectives=[
                objective.with_distance_specs(resolved_spec_by_declared_spec) for objective in declared_objectives
            ],
            data_matrix_producers=data_matrix_producers,
            distance_storage=DistanceStorageTypes(
                tuple(zip((spec.label for spec in resolved_specs), storage_types, strict=True))
            ),
        )
