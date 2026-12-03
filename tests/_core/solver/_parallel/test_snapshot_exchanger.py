import copy
import multiprocessing
import threading
from multiprocessing.queues import Queue

import numpy as np
import pytest

from max_div._core.solver._parallel import SnapshotExchanger, WorkerSnapshot

_CONTEXT = multiprocessing.get_context("spawn")


def _snapshot(worker: int, i_exchange: int) -> WorkerSnapshot:
    """Return a snapshot whose every field identifies the worker and the exchange, with 1 to 3 selected items."""
    return WorkerSnapshot(
        score=(1.0, float(worker), float(i_exchange)),
        selection=np.arange(worker % 3 + 1, dtype=np.int32) + 10 * i_exchange,
        progress_fraction=0.1 * i_exchange,
        iters_per_second=100.0 * worker + i_exchange,
    )


def _as_plain(snapshot_per_worker: dict[int, WorkerSnapshot]) -> dict[int, tuple]:
    """Return the snapshots as comparable tuples."""
    return {
        worker: (s.score, s.selection.tolist(), s.progress_fraction, s.iters_per_second)
        for worker, s in snapshot_per_worker.items()
    }


def _exchange_in_threads(exchanger: SnapshotExchanger, workers: list[int], n_exchanges: int) -> dict[int, list]:
    """Run each worker in its own thread with its own copy of the exchanger, as each worker process holds one.

    Returns:
        Per worker, what each of its exchanges returned, as comparable tuples.
    """
    returned: dict[int, list] = {worker: [] for worker in workers}

    def run(worker: int, own_exchanger: SnapshotExchanger) -> None:
        for i_exchange in range(n_exchanges):
            returned[worker].append(_as_plain(own_exchanger.exchange(worker, _snapshot(worker, i_exchange))))

    threads = [threading.Thread(target=run, args=(worker, copy.copy(exchanger))) for worker in workers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    return returned


def _exchange_in_process(exchanger: SnapshotExchanger, worker: int, results: Queue) -> None:
    """Exchange twice as the given worker in a spawned process, and put what the exchanges returned on the queue."""
    returned = [_as_plain(exchanger.exchange(worker, _snapshot(worker, i_exchange))) for i_exchange in range(2)]
    results.put((worker, returned))


# ==================================================================================================
#  Exchanges
# ==================================================================================================
def test_every_worker_receives_every_snapshot_of_each_exchange():
    """At each exchange, every worker gets the snapshots that all workers handed in for that exchange."""
    # --- arrange ----------------------
    workers = [3, 5, 8]
    exchanger = SnapshotExchanger(_CONTEXT, workers, k=3, score_length=3)

    # --- act --------------------------
    returned = _exchange_in_threads(exchanger, workers, n_exchanges=3)

    # --- assert -----------------------
    for i_exchange in range(3):
        expected = _as_plain({worker: _snapshot(worker, i_exchange) for worker in workers})
        assert all(returned[worker][i_exchange] == expected for worker in workers)


def test_a_partition_of_1_worker_never_waits():
    """A worker alone in its partition gets its own snapshot back at once."""
    # --- arrange ----------------------
    exchanger = SnapshotExchanger(_CONTEXT, [4], k=2, score_length=3)

    # --- act --------------------------
    returned = [exchanger.exchange(4, _snapshot(1, i_exchange)) for i_exchange in range(3)]

    # --- assert -----------------------
    assert [_as_plain(snapshot_per_worker) for snapshot_per_worker in returned] == [
        {4: _as_plain({1: _snapshot(1, i_exchange)})[1]} for i_exchange in range(3)
    ]


def test_returned_selections_are_independent_copies():
    """A returned selection does not change when a later exchange writes the shared memory."""
    # --- arrange ----------------------
    exchanger = SnapshotExchanger(_CONTEXT, [0], k=1, score_length=3)
    first = exchanger.exchange(0, _snapshot(0, 0))

    # --- act --------------------------
    _ = exchanger.exchange(0, _snapshot(0, 1))
    _ = exchanger.exchange(0, _snapshot(0, 2))

    # --- assert -----------------------
    assert first[0].selection.tolist() == [0]


def test_spawned_workers_exchange_through_the_inherited_shared_memory():
    """Workers in spawned processes, which inherit the exchanger at spawn, exchange as threads do."""
    # --- arrange ----------------------
    workers = [0, 1]
    exchanger = SnapshotExchanger(_CONTEXT, workers, k=2, score_length=3)
    results: Queue = _CONTEXT.Queue()
    processes = [
        _CONTEXT.Process(target=_exchange_in_process, args=(exchanger, worker, results), daemon=True)
        for worker in workers
    ]

    # --- act --------------------------
    for process in processes:
        process.start()
    returned = dict(results.get(timeout=60) for _ in workers)
    for process in processes:
        process.join(timeout=30)

    # --- assert -----------------------
    expected = [_as_plain({worker: _snapshot(worker, i_exchange) for worker in workers}) for i_exchange in range(2)]
    assert returned == {0: expected, 1: expected}


# ==================================================================================================
#  Broken barrier
# ==================================================================================================
def test_an_exchange_at_a_broken_barrier_raises():
    """After the barrier is broken, every exchange raises at once."""
    # --- arrange ----------------------
    exchanger = SnapshotExchanger(_CONTEXT, [0, 1], k=1, score_length=3)
    exchanger.break_barrier()

    # --- act / assert -----------------
    with pytest.raises(threading.BrokenBarrierError):
        exchanger.exchange(0, _snapshot(0, 0))


def test_breaking_the_barrier_releases_a_waiting_worker():
    """A worker that waits for a worker that never comes is released by breaking the barrier."""
    # --- arrange ----------------------
    exchanger = SnapshotExchanger(_CONTEXT, [0, 1], k=1, score_length=3)
    raised: list[BaseException] = []

    def wait_alone() -> None:
        try:
            exchanger.exchange(0, _snapshot(0, 0))
        except threading.BrokenBarrierError as error:
            raised.append(error)

    thread = threading.Thread(target=wait_alone)
    thread.start()

    # --- act --------------------------
    exchanger.break_barrier()
    thread.join(timeout=30)

    # --- assert -----------------------
    assert not thread.is_alive()
    assert len(raised) == 1
