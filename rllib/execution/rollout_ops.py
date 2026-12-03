import itertools
import logging
import time
from collections import Counter, defaultdict
from typing import List, Optional, Union

import tree

from ray.rllib.env.env_runner_group import EnvRunnerGroup
from ray.rllib.policy.sample_batch import (
    DEFAULT_POLICY_ID,
    SampleBatch,
    concat_samples,
)
from ray.rllib.utils.annotations import ExperimentalAPI, OldAPIStack
from ray.rllib.utils.metrics import NUM_AGENT_STEPS_SAMPLED, NUM_ENV_STEPS_SAMPLED
from ray.rllib.utils.sgd import standardized
from ray.rllib.utils.typing import EpisodeType, SampleBatchType

logger = logging.getLogger(__name__)

# Prefixes the actor manager tag that each continuous sampling call owns.
_CONTINUOUS_SAMPLE_TAG = "synchronous_parallel_sample"
_continuous_sample_calls = itertools.count()
# Bounds how long a returned request waits for its EnvRunner's next request.
_CONTINUOUS_POLL_S = 0.1
# Bounds how long a failed continuous sample waits for its calls in flight.
_CONTINUOUS_CLEANUP_S = 600.0


class UnretiredSampleCallsError(RuntimeError):
    """A failed continuous sample could not retire its calls in flight."""


@ExperimentalAPI
def synchronous_parallel_sample(
    *,
    worker_set: EnvRunnerGroup,
    max_agent_steps: Optional[int] = None,
    max_env_steps: Optional[int] = None,
    concat: bool = True,
    sample_timeout_s: Optional[float] = None,
    random_actions: bool = False,
    continuous: bool = False,
    _uses_new_env_runners: bool = False,
    _return_metrics: bool = False,
) -> Union[List[SampleBatchType], SampleBatchType, List[EpisodeType], EpisodeType]:
    """Runs parallel and synchronous rollouts on all remote workers.

    Waits for all workers to return from the remote calls. By default, sampling
    proceeds in rounds of one `sample()` call per healthy remote worker, and each
    round waits for its slowest call. With `continuous=True`, every healthy remote
    worker keeps one call in flight instead: a worker whose call returns receives
    its next call at once until the step quota is met. Then all calls in flight
    are awaited, and their samples are included, so long samples are not
    under-represented relative to short ones.

    If no remote workers exist (num_workers == 0), use the local worker
    for sampling.

    Alternatively to calling `worker.sample.remote()`, the user can provide a
    `remote_fn()`, which will be applied to the worker(s) instead.

    Args:
        worker_set: The EnvRunnerGroup to use for sampling.
        remote_fn: If provided, use `worker.apply.remote(remote_fn)` instead
            of `worker.sample.remote()` to generate the requests.
        max_agent_steps: Optional number of agent steps to be included in the
            final batch or list of episodes.
        max_env_steps: Optional number of environment steps to be included in the
            final batch or list of episodes.
        concat: Whether to aggregate all resulting batches or episodes. in case of
            batches the list of batches is concatinated at the end. in case of
            episodes all episode lists from workers are flattened into a single list.
        sample_timeout_s: The timeout in sec to use on the `foreach_env_runner` call.
            After this time, the call will return with a result (or not if all
            EnvRunners are stalling). If None, will block indefinitely and not timeout.
            Must be None with `continuous=True`, which waits for every call.
        continuous: Whether remote workers sample continuously until the quota is
            met, instead of in rounds. Results are ordered as rounds would order
            them: by each worker's call ordinal, then by worker ID.
        _uses_new_env_runners: Whether the new `EnvRunner API` is used. In this case
            episodes instead of `SampleBatch` objects are returned.

    Returns:
        The list of collected sample batch types or episode types (one for each parallel
        rollout worker in the given `worker_set`).

    .. testcode::

        # Define an RLlib Algorithm.
        from ray.rllib.algorithms.ppo import PPO, PPOConfig
        config = (
            PPOConfig()
            .environment("CartPole-v1")
        )
        algorithm = config.build()
        # 2 remote EnvRunners (num_env_runners=2):
        episodes = synchronous_parallel_sample(
            worker_set=algorithm.env_runner_group,
            _uses_new_env_runners=True,
            concat=False,
        )
        print(len(episodes))

    .. testoutput::

        2
    """
    # Only allow one of `max_agent_steps` or `max_env_steps` to be defined.
    assert not (max_agent_steps is not None and max_env_steps is not None)

    agent_or_env_steps = 0
    max_agent_or_env_steps = max_agent_steps or max_env_steps or None
    sample_batches_or_episodes = []
    all_stats_dicts = []

    random_action_kwargs = {} if not random_actions else {"random_actions": True}

    def num_steps(batch_or_episodes, stats_dict):
        return _num_steps_sampled(
            batch_or_episodes,
            stats_dict,
            count_agent_steps=bool(max_agent_steps),
            uses_new_env_runners=_uses_new_env_runners,
        )

    sample_continuously = continuous and worker_set.num_remote_workers() > 0
    if sample_continuously:
        if sample_timeout_s is not None:
            raise ValueError("continuous sampling waits for every `sample()` call")
        sample_batches_or_episodes, all_stats_dicts = _sample_continuously(
            worker_set=worker_set,
            sample=(
                (lambda w: (w.sample(**random_action_kwargs), w.get_metrics()))
                if _return_metrics
                else (lambda w: (w.sample(**random_action_kwargs), None))
            ),
            num_steps=lambda batch_or_episodes: num_steps(batch_or_episodes, None),
            max_steps=max_agent_or_env_steps,
        )

    # Stop collecting batches as soon as one criterium is met.
    while not sample_continuously and (
        (max_agent_or_env_steps is None and agent_or_env_steps == 0)
        or (
            max_agent_or_env_steps is not None
            and agent_or_env_steps < max_agent_or_env_steps
        )
    ):
        # No remote workers in the set -> Use local worker for collecting
        # samples.
        if worker_set.num_remote_workers() <= 0:
            sampled_data = [worker_set.local_env_runner.sample(**random_action_kwargs)]
            if _return_metrics:
                stats_dicts = [worker_set.local_env_runner.get_metrics()]
        # Loop over remote workers' `sample()` method in parallel.
        else:
            sampled_data = worker_set.foreach_env_runner(
                (
                    (lambda w: w.sample(**random_action_kwargs))
                    if not _return_metrics
                    else (lambda w: (w.sample(**random_action_kwargs), w.get_metrics()))
                ),
                local_env_runner=False,
                timeout_seconds=sample_timeout_s,
            )
            # Nothing was returned (maybe all workers are stalling) or no healthy
            # remote workers left: Break.
            # There is no point staying in this loop, since we will not be able to
            # get any new samples if we don't have any healthy remote workers left.
            if not sampled_data or worker_set.num_healthy_remote_workers() <= 0:
                if not sampled_data:
                    logger.warning(
                        "No samples returned from remote workers. If you have a "
                        "slow environment or model, consider increasing the "
                        "`sample_timeout_s` or decreasing the "
                        "`rollout_fragment_length` in `AlgorithmConfig.env_runners()."
                    )
                elif worker_set.num_healthy_remote_workers() <= 0:
                    logger.warning(
                        "No healthy remote workers left. Trying to restore workers ..."
                    )
                break

            if _return_metrics:
                stats_dicts = [s[1] for s in sampled_data]
                sampled_data = [s[0] for s in sampled_data]

        # Update our counters for the stopping criterion of the while loop.
        if _return_metrics:
            agent_or_env_steps += sum(
                num_steps(None, stat_dict) for stat_dict in stats_dicts
            )
            sample_batches_or_episodes.extend(sampled_data)
            all_stats_dicts.extend(stats_dicts)
        else:
            for batch_or_episode in sampled_data:
                agent_or_env_steps += num_steps(batch_or_episode, None)
                sample_batches_or_episodes.append(batch_or_episode)
                # Break out (and ignore the remaining samples) if max timesteps (batch
                # size) reached. We want to avoid collecting batches that are too large
                # only because of a failed/restarted worker causing a second iteration
                # of the main loop.
                if (
                    max_agent_or_env_steps is not None
                    and agent_or_env_steps >= max_agent_or_env_steps
                ):
                    break

    if concat is True:
        # If we have episodes flatten the episode list.
        if _uses_new_env_runners:
            sample_batches_or_episodes = tree.flatten(sample_batches_or_episodes)
        # Otherwise we concatenate the `SampleBatch` objects
        else:
            sample_batches_or_episodes = concat_samples(sample_batches_or_episodes)

    if _return_metrics:
        return sample_batches_or_episodes, all_stats_dicts
    return sample_batches_or_episodes


def _num_steps_sampled(
    batch_or_episodes, stats_dict, *, count_agent_steps, uses_new_env_runners
):
    """Counts the steps of one `sample()` result, from its metrics if given."""
    if stats_dict is not None:
        if count_agent_steps:
            return sum(
                int(agent_stat)
                for agent_stat in stats_dict[NUM_AGENT_STEPS_SAMPLED].values()
            )
        return int(stats_dict.get(NUM_ENV_STEPS_SAMPLED, 0))
    if count_agent_steps:
        return (
            sum(e.agent_steps() for e in batch_or_episodes)
            if uses_new_env_runners
            else batch_or_episodes.agent_steps()
        )
    return (
        sum(e.env_steps() for e in batch_or_episodes)
        if uses_new_env_runners
        else batch_or_episodes.env_steps()
    )


def _sample_continuously(*, worker_set, sample, num_steps, max_steps):
    """Keeps one `sample()` call in flight per healthy remote worker.

    A returned call is re-issued to its worker until `max_steps` is met (with
    `max_steps=None`, each worker receives one call). Every call in flight is then
    awaited, and its result is kept. The quota counts the returned samples, not
    their metrics. A worker that fails receives no further call, so once every
    worker has failed, the results so far are returned even below the quota.
    The calls carry a tag unique to this invocation. An exception ends the
    invocation only after its calls in flight have returned or failed.

    Returns:
        The results and their metrics, ordered by each worker's call ordinal and
        then by worker ID.

    Raises:
        UnretiredSampleCallsError: If, after an exception, the calls in flight do
            not return or fail within `_CONTINUOUS_CLEANUP_S`, or fetching them
            fails without retiring any. The exception is its context.
    """
    tag = f"{_CONTINUOUS_SAMPLE_TAG}:{next(_continuous_sample_calls)}"

    # Calls issued to each worker whose results this invocation has not received.
    unreceived = Counter()

    def issue(worker_ids):
        # The actor manager addresses every worker when given no worker IDs.
        if worker_ids:
            worker_set.foreach_env_runner_async(
                sample, tag=tag, remote_worker_ids=worker_ids
            )
            unreceived.update(worker_ids)

    num_returned = defaultdict(int)
    returned = []
    steps = 0
    try:
        issue(worker_set.healthy_worker_ids())
        while worker_set.num_in_flight_async_reqs(tag) > 0:
            ready = worker_set.fetch_ready_async_reqs(
                tags=tag, timeout_seconds=_CONTINUOUS_POLL_S
            )
            for worker_id, (batch_or_episodes, stats_dict) in ready:
                unreceived[worker_id] -= 1
                returned.append(
                    (num_returned[worker_id], worker_id, batch_or_episodes, stats_dict)
                )
                num_returned[worker_id] += 1
                steps += num_steps(batch_or_episodes)
            if max_steps is not None and steps < max_steps:
                issue([worker_id for worker_id, _ in ready])
    finally:
        # Reached with calls in flight only when an exception ends the loop.
        _retire_calls(worker_set, tag, unreceived)

    if worker_set.num_healthy_remote_workers() <= 0:
        logger.warning("No healthy remote workers left. Trying to restore workers ...")
    returned.sort(key=lambda result: result[:2])
    return [r[2] for r in returned], [r[3] for r in returned]


def _retire_calls(worker_set, tag, unreceived):
    """Waits for the calls in flight under `tag` and discards their results."""
    deadline = time.monotonic() + _CONTINUOUS_CLEANUP_S
    while (pending := worker_set.num_in_flight_async_reqs(tag)) > 0:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            for worker_id, _ in worker_set.fetch_ready_async_reqs(
                tags=tag, timeout_seconds=remaining
            ):
                unreceived[worker_id] -= 1
        except Exception:
            logger.exception("Discarding a call of a failed continuous sample")
            if worker_set.num_in_flight_async_reqs(tag) == pending:
                # The fetch retired no call, so retrying it cannot either.
                break
    pending = worker_set.num_in_flight_async_reqs(tag)
    if pending > 0:
        raise UnretiredSampleCallsError(
            f"{pending} sample calls of a failed continuous sample are still in "
            "flight; calls not received from EnvRunners "
            f"{sorted(worker for worker, count in unreceived.items() if count > 0)}"
        )


@OldAPIStack
def standardize_fields(samples: SampleBatchType, fields: List[str]) -> SampleBatchType:
    """Standardize fields of the given SampleBatch"""
    wrapped = False

    if isinstance(samples, SampleBatch):
        samples = samples.as_multi_agent()
        wrapped = True

    for policy_id in samples.policy_batches:
        batch = samples.policy_batches[policy_id]
        for field in fields:
            if field in batch:
                batch[field] = standardized(batch[field])

    if wrapped:
        samples = samples.policy_batches[DEFAULT_POLICY_ID]

    return samples
