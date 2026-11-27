import unittest

import gymnasium as gym
import numpy as np
import pytest

from ray.rllib.env.single_agent_episode import SingleAgentEpisode
from ray.rllib.env.utils.infinite_lookback_buffer import InfiniteLookbackBuffer
from ray.rllib.utils.numpy import convert_to_numpy
from ray.rllib.utils.spaces.ragged import RaggedArray, RaggedBatch
from ray.rllib.utils.spaces.space_utils import batch, get_dummy_batch_for_space
from ray.rllib.utils.test_utils import check
from ray.rllib.utils.torch_utils import convert_to_torch_tensor


class TestInfiniteLookbackBuffer(unittest.TestCase):
    space = gym.spaces.Dict(
        {
            "a": gym.spaces.Discrete(4),
            "b": gym.spaces.Box(0.0, 3.0, (2, 3), np.float32),
            "c": gym.spaces.Tuple(
                [
                    gym.spaces.MultiDiscrete([4, 4]),
                    gym.spaces.Box(0.0, 3.0, (1,), np.float32),
                ]
            ),
        }
    )

    buffer_0 = {
        "a": 0,
        "b": np.array([[0, 0, 0], [0, 0, 0]], np.float32),
        "c": (np.array([0, 0]), np.array([0], np.float32)),
    }
    buffer_0_one_hot = {
        "a": np.array([0.0, 0.0, 0.0, 0.0], np.float32),
        "b": np.array([[0, 0, 0], [0, 0, 0]], np.float32),
        "c": (np.array([0, 0, 0, 0, 0, 0, 0, 0]), np.array([0], np.float32)),
    }
    buffer_1 = {
        "a": 1,
        "b": np.array([[1, 1, 1], [1, 1, 1]], np.float32),
        "c": (np.array([1, 1]), np.array([1], np.float32)),
    }
    buffer_2 = {
        "a": 2,
        "b": np.array([[2, 2, 2], [2, 2, 2]], np.float32),
        "c": (np.array([2, 2]), np.array([2], np.float32)),
    }
    buffer_3 = {
        "a": 3,
        "b": np.array([[3, 3, 3], [3, 3, 3]], np.float32),
        "c": (np.array([3, 3]), np.array([3], np.float32)),
    }

    def test_append_and_pop(self):
        buffer = InfiniteLookbackBuffer(data=[0, 1, 2, 3])
        self.assertTrue(len(buffer), 4)
        buffer.append(4)
        self.assertTrue(len(buffer), 5)
        buffer.append(5)
        self.assertTrue(len(buffer), 6)
        buffer.pop()
        self.assertTrue(len(buffer), 5)
        buffer.pop()
        self.assertTrue(len(buffer), 4)
        buffer.append(10)
        self.assertTrue(len(buffer), 5)
        check(buffer.data, [0, 1, 2, 3, 10])
        buffer.finalize()

        # Even after finalizing, we can still add data to the buffer.
        buffer.append(11)
        self.assertTrue(buffer.get(indices=-1) == 11)
        test = buffer.get(indices=[-2, -1])
        self.assertTrue(np.all(test == np.array([10, 11])))
        self.assertTrue(isinstance(test, np.ndarray))

        buffer.extend([12, 13])
        self.assertTrue(buffer.get(indices=-1) == 13)
        test = buffer.get(indices=[-2, -1])
        self.assertTrue(np.all(test == np.array([12, 13])))
        self.assertTrue(isinstance(test, np.ndarray))

        buffer.pop()
        self.assertTrue(buffer.get(indices=-1) == 12)
        self.assertTrue(buffer.get(indices=0) == 0)

    def test_complex_structs(self):
        buffer = InfiniteLookbackBuffer(data=[self.space.sample() for _ in range(4)])
        self.assertTrue(len(buffer), 4)
        buffer.append(self.space.sample())
        self.assertTrue(len(buffer), 5)
        buffer.append(self.space.sample())
        self.assertTrue(len(buffer), 6)

        buffer.finalize()

        self.assertTrue(isinstance(buffer.data, dict))
        self.assertTrue(isinstance(buffer.data["a"], np.ndarray))
        self.assertTrue(isinstance(buffer.data["b"], np.ndarray))
        self.assertTrue(isinstance(buffer.data["c"], tuple))
        self.assertTrue(isinstance(buffer.data["c"][0], np.ndarray))
        self.assertTrue(isinstance(buffer.data["c"][1], np.ndarray))

    def test_lookback(self):
        buffer = InfiniteLookbackBuffer(data=[0, 1, 2, 3], lookback=2)
        self.assertTrue(len(buffer), 2)
        data_no_lookback = buffer.get()
        check(data_no_lookback, [2, 3])
        buffer.append(4)
        self.assertTrue(len(buffer), 3)
        buffer.append(5)
        self.assertTrue(len(buffer), 4)
        data_no_lookback = buffer.get()
        check(data_no_lookback, [2, 3, 4, 5])
        buffer.pop()
        self.assertTrue(len(buffer), 3)
        data_no_lookback = buffer.get()
        check(data_no_lookback, [2, 3, 4])

    def test_get_with_lookback(self):
        """Tests `get` and `getitem` functionalities with a lookback range > 0."""
        buffer = InfiniteLookbackBuffer(data=[0, 1, 2, 3, 4], lookback=2)

        # Test on ongoing and finalized buffer.
        for finalized in [False, True]:
            if finalized:
                buffer.finalize()

            self.assertTrue(len(buffer), 3)
            # No args: Expect all contents excluding lookback buffer.
            check(buffer.get(), [2, 3, 4])
            check(buffer[:], [2, 3, 4])
            # Individual negative indices (include lookback buffer).
            check(buffer.get(-1), 4)
            check(buffer[-1], 4)
            check(buffer.get(-2), 3)
            check(buffer[-2], 3)
            check(buffer.get(-4), 1)
            check(buffer[-4], 1)
            check(buffer.get([-4]), [1])
            check(buffer[-4:-3], [1])
            self.assertRaises(IndexError, lambda: buffer.get(-6))
            self.assertRaises(IndexError, lambda: buffer[-6])
            self.assertRaises(IndexError, lambda: buffer.get(-1000))
            self.assertRaises(IndexError, lambda: buffer[-1000])
            # Individual positive indices (do NOT include lookback buffer).
            check(buffer.get(0), 2)
            check(buffer[0], 2)
            check(buffer.get(1), 3)
            check(buffer[1], 3)
            check(buffer.get(2), 4)
            check(buffer[2], 4)
            check(buffer.get([2]), [4])
            check(buffer[2:3], [4])
            self.assertRaises(IndexError, lambda: buffer.get(3))
            self.assertRaises(IndexError, lambda: buffer[3])
            self.assertRaises(IndexError, lambda: buffer.get(1000))
            self.assertRaises(IndexError, lambda: buffer[1000])
            # List of negative indices (include lookback buffer).
            check(buffer.get([-4, -5]), [1, 0])
            check(buffer.get([-1]), [4])
            check(buffer[-1:], [4])
            check(buffer.get([-5]), [0])
            check(buffer[-5:-4], [0])
            self.assertRaises(IndexError, lambda: buffer.get([-6]))
            self.assertRaises(IndexError, lambda: buffer.get([-1, -6]))
            self.assertRaises(IndexError, lambda: buffer.get([-1000]))
            # List of positive indices (do NOT include lookback buffer).
            check(buffer.get([1, 0, 2]), [3, 2, 4])
            check(buffer.get([0, 2, 1]), [2, 4, 3])
            self.assertRaises(IndexError, lambda: buffer.get([6]))
            self.assertRaises(IndexError, lambda: buffer.get([1, 6]))
            self.assertRaises(IndexError, lambda: buffer.get([1000]))
            # List of positive and negative indices (do NOT include lookback buffer).
            check(buffer.get([1, 0, -2]), [3, 2, 3])
            check(buffer.get([-3, 1, -1]), [2, 3, 4])
            # Slices.
            # Type: [None:...]
            check(buffer.get(slice(None, None)), [2, 3, 4])
            check(buffer.get(slice(None, 2)), [2, 3])
            check(buffer[:2], [2, 3])
            check(buffer.get(slice(3)), [2, 3, 4])
            check(buffer[:3], [2, 3, 4])
            check(buffer.get(slice(None, -1)), [2, 3])
            check(buffer[:-1], [2, 3])
            check(buffer.get(slice(None, -2)), [2])
            check(buffer[:-2], [2])
            # Type: [...:None]
            check(buffer.get(slice(2, None)), [4])
            check(buffer[2:], [4])
            check(buffer.get(slice(2, 5)), [4])
            check(buffer[2:5], [4])
            check(buffer.get(slice(1, None)), [3, 4])
            check(buffer[1:], [3, 4])
            check(buffer.get(slice(1, 5)), [3, 4])
            check(buffer[1:5], [3, 4])
            check(buffer.get(slice(-1, None)), [4])
            check(buffer[-1:], [4])
            check(buffer.get(slice(-1, 5)), [4])
            check(buffer[-1:5], [4])
            check(buffer.get(slice(-4, None)), [1, 2, 3, 4])
            check(buffer[-4:], [1, 2, 3, 4])
            check(buffer.get(slice(-4, 5)), [1, 2, 3, 4])
            check(buffer[-4:5], [1, 2, 3, 4])
            # Type: [-n:-m]
            check(buffer.get(slice(-2, -1)), [3])
            check(buffer[-2:-1], [3])
            check(buffer.get(slice(-3, -1)), [2, 3])
            check(buffer[-3:-1], [2, 3])
            check(buffer.get(slice(-4, -2)), [1, 2])
            check(buffer[-4:-2], [1, 2])
            check(buffer.get(slice(-4, -1)), [1, 2, 3])
            check(buffer[-4:-1], [1, 2, 3])
            check(buffer.get(slice(-5, -1)), [0, 1, 2, 3])
            check(buffer[-5:-1], [0, 1, 2, 3])
            check(buffer.get(slice(-6, -2)), [0, 1, 2])
            check(buffer[-6:-2], [0, 1, 2])
            # Type: [+n:+m]
            check(buffer.get(slice(0, 1)), [2])
            check(buffer[0:1], [2])
            check(buffer.get(slice(0, 2)), [2, 3])
            check(buffer[0:2], [2, 3])
            check(buffer.get(slice(0, 3)), [2, 3, 4])
            check(buffer[0:3], [2, 3, 4])
            check(buffer.get(slice(1, 2)), [3])
            check(buffer[1:2], [3])
            check(buffer.get(slice(1, 3)), [3, 4])
            check(buffer[1:3], [3, 4])
            check(buffer.get(slice(2, 3)), [4])
            check(buffer[2:3], [4])
            # Type: [+n:-m]
            check(buffer.get(slice(0, -1)), [2, 3])
            check(buffer[0:-1], [2, 3])
            check(buffer.get(slice(0, -2)), [2])
            check(buffer[0:-2], [2])
            check(buffer.get(slice(1, -1)), [3])
            check(buffer[1:-1], [3])

        # Check the type on the finalized buffer (numpy arrays).
        data = buffer.get([1, 0, 2])
        self.assertTrue(isinstance(data, np.ndarray))
        check(data, [3, 2, 4])

    def test_get_with_lookback_and_fill(self):
        """Tests the `fill` argument of `get` with a lookback range >0."""
        buffer = InfiniteLookbackBuffer(
            data=[0, 1, 2, 3, 4, 5],
            lookback=3,
            # Specify a space, so we can fill and one-hot discrete data properly.
            space=gym.spaces.Discrete(6),
        )

        # Test on ongoing and finalized buffer.
        for finalized in [False, True]:
            if finalized:
                buffer.finalize()

            self.assertTrue(len(buffer), 3)

            # Individual indices with fill.
            check(buffer.get(-10, fill=10), 10)
            check(buffer.get(-3, fill=10), 3)
            check(buffer.get(-2, fill=10), 4)
            check(buffer.get(-1, fill=10), 5)
            check(buffer.get(0, fill=10), 3)
            check(buffer.get(2, fill=10), 5)
            check(buffer.get(100, fill=10), 10)

            # Left fill.
            check(buffer.get(slice(-8, None), fill=10), [10, 10, 0, 1, 2, 3, 4, 5])
            check(buffer.get(slice(-9, None), fill=10), [10, 10, 10, 0, 1, 2, 3, 4, 5])
            check(
                buffer.get(slice(-10, None), fill=11),
                [11, 11, 11, 11, 0, 1, 2, 3, 4, 5],
            )
            check(buffer.get(slice(-10, -4), fill=11), [11, 11, 11, 11, 0, 1])
            # Both start stop on left side.
            check(buffer.get(slice(-10, -9), fill=0), [0])
            check(buffer.get(slice(-20, -15), fill=0), [0, 0, 0, 0, 0])
            check(buffer.get(slice(-1001, -1000), fill=6), [6])
            # Both start stop on right side.
            check(buffer.get(slice(10, 15), fill=0), [0, 0, 0, 0, 0])
            check(buffer.get(slice(15, 17), fill=0), [0, 0])
            check(buffer.get(slice(1000, 1001), fill=6), [6])
            # Right fill.
            check(buffer.get(slice(2, 8), fill=12), [5, 12, 12, 12, 12, 12])
            check(buffer.get(slice(1, 7), fill=13), [4, 5, 13, 13, 13, 13])
            check(buffer.get(slice(1, 5), fill=-14), [4, 5, -14, -14])
            # No fill necessary (even though requested).
            check(buffer.get(slice(-5, None), fill=999), [1, 2, 3, 4, 5])
            check(buffer.get(slice(-6, -1), fill=999), [0, 1, 2, 3, 4])
            check(buffer.get(slice(0, 2), fill=999), [3, 4])
            check(buffer.get(slice(1, None), fill=999), [4, 5])
            check(buffer.get(slice(None, 3), fill=999), [3, 4, 5])

        # Check the type on the finalized buffer (numpy arrays).
        data = buffer.get(slice(15, 17), fill=0)
        self.assertTrue(isinstance(data, np.ndarray))
        check(data, [0, 0])

    def test_get_with_fill_and_neg_indices_into_lookback_buffer(self):
        """Tests the `fill` argument of `get` with a lookback range >0."""
        buffer = InfiniteLookbackBuffer(
            data=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            lookback=4,
            # Specify a space, so we can fill and one-hot discrete data properly.
            space=gym.spaces.Discrete(11),
        )

        # Test on ongoing and finalized buffer.
        for finalized in [False, True]:
            if finalized:
                buffer.finalize()

            self.assertTrue(len(buffer), 7)

            # Lokback buffer is [0, 1, 2, 3]
            # Individual indices with negative indices into lookback buffer.
            check(buffer.get(-1, neg_index_as_lookback=True), 3)
            check(buffer.get(-2, neg_index_as_lookback=True), 2)
            check(buffer.get(-3, neg_index_as_lookback=True), 1)
            check(buffer.get(-4, neg_index_as_lookback=True), 0)
            check(buffer.get([-1, -3], neg_index_as_lookback=True), [3, 1])
            # Slices with negative indices into lookback buffer.
            check(buffer.get(slice(-2, -1), neg_index_as_lookback=True), [2])
            check(buffer.get(slice(-2, 0), neg_index_as_lookback=True), [2, 3])
            check(
                buffer.get(slice(-2, 4), neg_index_as_lookback=True),
                [2, 3, 4, 5, 6, 7],
            )
            check(
                buffer.get(slice(-2, None), neg_index_as_lookback=True),
                [2, 3, 4, 5, 6, 7, 8, 9, 10],
            )
            # With left fill.
            check(buffer.get(-8, fill=10, neg_index_as_lookback=True), 10)
            check(buffer.get(-800, fill=10, neg_index_as_lookback=True), 10)
            check(buffer.get([-8, -1], fill=9, neg_index_as_lookback=True), [9, 3])
            check(
                buffer.get(slice(-8, 0), fill=10, neg_index_as_lookback=True),
                [10, 10, 10, 10, 0, 1, 2, 3],
            )
            check(
                buffer.get(slice(-7, 1), fill=10, neg_index_as_lookback=True),
                [10, 10, 10, 0, 1, 2, 3, 4],
            )
            check(
                buffer.get(slice(-6, None), fill=11, neg_index_as_lookback=True),
                [11, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            )
            check(
                buffer.get(slice(-10, -4), fill=11, neg_index_as_lookback=True),
                [11, 11, 11, 11, 11, 11],
            )
            # Both start stop on left side.
            check(buffer.get(slice(-10, -9), fill=0, neg_index_as_lookback=True), [0])
            check(
                buffer.get(slice(-20, -15), fill=0, neg_index_as_lookback=True),
                [0, 0, 0, 0, 0],
            )
            check(
                buffer.get(slice(-1001, -1000), fill=6, neg_index_as_lookback=True),
                [6],
            )
            # Both start stop on right side.
            check(
                buffer.get(slice(10, 15), fill=0, neg_index_as_lookback=True),
                [0, 0, 0, 0, 0],
            )
            check(buffer.get(slice(15, 17), fill=0, neg_index_as_lookback=True), [0, 0])
            check(
                buffer.get(slice(1000, 1001), fill=6, neg_index_as_lookback=True),
                [6],
            )
            # Right fill.
            check(buffer.get(8, fill=10, neg_index_as_lookback=True), 10)
            check(buffer.get(800, fill=10, neg_index_as_lookback=True), 10)
            check(buffer.get([8, 1], fill=9, neg_index_as_lookback=True), [9, 5])
            check(
                buffer.get(slice(-2, 8), fill=12, neg_index_as_lookback=True),
                [2, 3, 4, 5, 6, 7, 8, 9, 10, 12],
            )
            check(
                buffer.get(slice(-1, 9), fill=13, neg_index_as_lookback=True),
                [3, 4, 5, 6, 7, 8, 9, 10, 13, 13],
            )
            check(
                buffer.get(slice(-1, 5), fill=-14, neg_index_as_lookback=True),
                [3, 4, 5, 6, 7, 8],
            )
            # No fill necessary (even though requested).
            check(
                buffer.get(slice(-1, None), fill=999, neg_index_as_lookback=True),
                [3, 4, 5, 6, 7, 8, 9, 10],
            )
            check(
                buffer.get(slice(-4, -1), fill=999, neg_index_as_lookback=True),
                [0, 1, 2],
            )
            check(
                buffer.get(slice(-1, 2), fill=999, neg_index_as_lookback=True),
                [3, 4, 5],
            )

        # Check the type on the finalized buffer (numpy arrays).
        data = buffer.get(slice(-17, -15), fill=0, neg_index_as_lookback=True)
        self.assertTrue(isinstance(data, np.ndarray))
        check(data, [0, 0])
        data = buffer.get([-3, -1], fill=0, neg_index_as_lookback=True)
        self.assertTrue(isinstance(data, np.ndarray))
        check(data, [1, 3])

    def test_get_with_fill_0_and_zero_hot(self):
        """Tests, whether zero-hot is properly done when fill=0."""
        buffer = InfiniteLookbackBuffer(
            data=[0, 1, 0, 1],
            # Specify a space, so we can fill and one-hot discrete data properly.
            space=gym.spaces.Discrete(2),
        )

        # Test on ongoing and finalized buffer.
        for finalized in [False, True]:
            if finalized:
                buffer.finalize()

            self.assertTrue(len(buffer), 4)

            # Right side fill 0. Should be zero-hot.
            check(buffer.get(4, fill=0, one_hot_discrete=True), [0, 0])
            check(
                buffer.get(
                    -1,
                    neg_index_as_lookback=True,
                    fill=0,
                    one_hot_discrete=True,
                ),
                [0, 0],
            )

    def test_get_with_complex_space(self):
        """Tests, whether zero-hot is properly done when fill=0."""
        buffer = InfiniteLookbackBuffer(
            data=[
                get_dummy_batch_for_space(
                    space=self.space,
                    batch_size=0,
                    fill_value=float(i),
                )
                for i in range(4)
            ],
            lookback=2,
            # Specify a space, so we can fill and one-hot discrete data properly.
            space=self.space,
        )

        # Test on ongoing and finalized buffer.
        for finalized in [False, True]:
            if finalized:
                buffer.finalize()

                def batch_(s):
                    return batch(s)

            else:

                def batch_(s):
                    return s

            self.assertTrue(len(buffer), 2)

            check(buffer.get(-1), self.buffer_3)
            check(buffer.get(-2), self.buffer_2)
            check(buffer.get(-3), self.buffer_1)
            check(buffer.get(-4), self.buffer_0)
            check(buffer.get(-5, fill=0.0), self.buffer_0)
            check(buffer.get([-5, 5], fill=0.0), batch_([self.buffer_0, self.buffer_0]))
            check(buffer.get([-5, 1], fill=0.0), batch_([self.buffer_0, self.buffer_3]))
            check(
                buffer.get([1, -10], fill=0.0), batch_([self.buffer_3, self.buffer_0])
            )
            check(
                buffer.get([-10], fill=0.0, one_hot_discrete=True),
                batch_([self.buffer_0_one_hot]),
            )
            check(buffer.get(slice(0, 1), fill=0.0), batch_([self.buffer_2]))
            check(
                buffer.get(slice(1, 3), fill=0.0),
                batch_([self.buffer_3, self.buffer_0]),
            )
            check(
                buffer.get(slice(-10, -12), fill=0.0),
                batch_([self.buffer_0, self.buffer_0]),
            )
            check(
                buffer.get(slice(-10, -12), fill=0.0, neg_index_as_lookback=True),
                batch_([self.buffer_0, self.buffer_0]),
            )
            check(
                buffer.get(slice(100, 98), fill=0.0, neg_index_as_lookback=True),
                batch_([self.buffer_0, self.buffer_0]),
            )
            check(
                buffer.get(slice(100, 98), fill=0.0),
                batch_([self.buffer_0, self.buffer_0]),
            )

    def test_set(self):
        buffer = InfiniteLookbackBuffer(
            data=[0, 1, 2, 3, 4, 5, 6, 7],
            lookback=2,
        )
        # Directly via the []-notation.
        buffer[0:2] = [200, 300]
        check(buffer.data, [0, 1, 200, 300, 4, 5, 6, 7])
        buffer[-1] = 700
        check(buffer.data, [0, 1, 200, 300, 4, 5, 6, 700])
        buffer[-3] = 500
        check(buffer.data, [0, 1, 200, 300, 4, 500, 6, 700])
        buffer[-4:-2] = [400, 5000]
        check(buffer.data, [0, 1, 200, 300, 400, 5000, 6, 700])
        buffer[0] = 2000
        check(buffer.data, [0, 1, 2000, 300, 400, 5000, 6, 700])
        buffer[-4:-1] = [400, 5000, 60]
        check(buffer.data, [0, 1, 2000, 300, 400, 5000, 60, 700])

        # Reset to initial values (excluding lookback buffer).
        buffer[:] = [2, 3, 4, 5, 6, 7]
        check(buffer.data, [0, 1, 2, 3, 4, 5, 6, 7])

        # Via the `set` method.
        buffer.set([200, 300], at_indices=slice(0, 2))
        check(buffer.data, [0, 1, 200, 300, 4, 5, 6, 7])
        buffer.set(700, at_indices=-1)
        check(buffer.data, [0, 1, 200, 300, 4, 5, 6, 700])
        buffer.set(500, at_indices=-3)
        check(buffer.data, [0, 1, 200, 300, 4, 500, 6, 700])
        buffer.set([400, 5000], at_indices=slice(-4, -2))
        check(buffer.data, [0, 1, 200, 300, 400, 5000, 6, 700])
        buffer.set(2000, at_indices=0)
        check(buffer.data, [0, 1, 2000, 300, 400, 5000, 6, 700])
        buffer.set([400, 5000, 60], at_indices=slice(-4, -1))
        check(buffer.data, [0, 1, 2000, 300, 400, 5000, 60, 700])
        # Check "out of index" conditions.
        self.assertRaises(IndexError, lambda: buffer.set(100, at_indices=-100))
        self.assertRaises(
            IndexError,
            lambda: buffer.set(100, at_indices=-3, neg_index_as_lookback=True),
        )
        self.assertRaises(
            IndexError,
            lambda: buffer.set(100, at_indices=-9, neg_index_as_lookback=False),
        )
        self.assertRaises(IndexError, lambda: buffer.set(100, at_indices=6))
        self.assertRaises(IndexError, lambda: buffer.set(100, at_indices=100))

        # Reset to initial values (excluding lookback buffer).
        buffer.set([2, 3, 4, 5, 6, 7])
        check(buffer.data, [0, 1, 2, 3, 4, 5, 6, 7])

        # Via the `set` method with going into the lookback buffer.
        buffer.set([100, 200, 300], at_indices=slice(-1, 2), neg_index_as_lookback=True)
        check(buffer.data, [0, 100, 200, 300, 4, 5, 6, 7])
        buffer.set(-999, at_indices=-2, neg_index_as_lookback=True)
        check(buffer.data, [-999, 100, 200, 300, 4, 5, 6, 7])
        buffer.set([-998, 1000], at_indices=slice(-2, 0), neg_index_as_lookback=True)
        check(buffer.data, [-998, 1000, 200, 300, 4, 5, 6, 7])
        buffer.set(2000, at_indices=0, neg_index_as_lookback=True)
        check(buffer.data, [-998, 1000, 2000, 300, 4, 5, 6, 7])
        # Negative steps.
        buffer.set([-1, -4], at_indices=slice(3, 1, -1), neg_index_as_lookback=True)
        check(buffer.data, [-998, 1000, 2000, 300, -4, -1, 6, 7])
        buffer.set([-10, -40, -30], at_indices=slice(3, 0, -1))
        check(buffer.data, [-998, 1000, 2000, -30, -40, -10, 6, 7])
        # Check proper error handling if provided new_data is larger/smaller than slice.
        self.assertRaises(
            IndexError,
            lambda: buffer.set([100, 101], at_indices=slice(0, 1)),
        )

    def test_set_with_complex_space(self):
        """Tests setting data in a buffer using a complex space."""
        buffer = InfiniteLookbackBuffer(
            data=[
                get_dummy_batch_for_space(
                    space=self.space,
                    batch_size=0,
                    fill_value=float(i),
                )
                for i in range(10)
            ],
            lookback=2,
            space=self.space,
        )
        # Directly via the []-notation.
        buffer[0:2] = [self.buffer_1, self.buffer_3]
        # Lookback buffer (untouched).
        check(buffer.data[0], self.buffer_0)
        check(buffer.data[1], self.buffer_1)
        # Actual buffer has been changed by our set above.
        check(buffer.data[2], self.buffer_1)
        check(buffer.data[3], self.buffer_3)


@pytest.mark.parametrize(
    "space",
    [
        gym.spaces.Discrete(5),
        gym.spaces.Box(0, 1, shape=()),
        gym.spaces.Box(0, 1, shape=(2, 2)),
        gym.spaces.MultiDiscrete([2, 3]),
        gym.spaces.MultiDiscrete(np.array([[2, 3], [4, 5]])),
        gym.spaces.Dict(a=gym.spaces.Discrete(4), b=gym.spaces.Box(0, 1, shape=(2, 2))),
        gym.spaces.Dict(
            a=gym.spaces.MultiDiscrete(np.array([2, 3])),
            b=gym.spaces.Dict(
                b=gym.spaces.Discrete(4), c=gym.spaces.Box(0, 1, shape=(2, 2))
            ),
        ),
        gym.spaces.Tuple([gym.spaces.Discrete(4), gym.spaces.Box(0, 1, shape=(2, 2))]),
        gym.spaces.Tuple(
            [
                gym.spaces.Discrete(4),
                gym.spaces.Tuple(
                    [gym.spaces.Discrete(4), gym.spaces.Box(0, 1, shape=(2, 2))]
                ),
            ]
        ),
    ],
)
def test_get_set_state(space):
    buffer = InfiniteLookbackBuffer(
        data=[space.sample() for _ in range(5)],
    )
    state = buffer.get_state()
    roundtrip_buffer = InfiniteLookbackBuffer.from_state(state)
    assert buffer == roundtrip_buffer

    for _ in range(3):
        buffer.append(space.sample())

    # finalize
    buffer.finalize()
    state = buffer.get_state()
    roundtrip_buffer = InfiniteLookbackBuffer.from_state(state)
    assert buffer == roundtrip_buffer

    for _ in range(3):
        buffer.append(space.sample())


@pytest.mark.parametrize("dtype,start", [(np.int64, 2**54), (np.uint64, 2**63 + 7)])
def test_finalized_ragged_lookback_fill_and_replace(dtype, start):
    space = gym.spaces.Sequence(
        gym.spaces.Box(0, np.iinfo(dtype).max, shape=(1,), dtype=dtype), stack=True
    )

    def row(*values):
        return np.asarray(values, dtype=dtype).reshape(-1, 1)

    buffer = InfiniteLookbackBuffer(
        RaggedBatch([row(start), row(), row(start + 1, start + 2)]),
        lookback=1,
        space=space,
    )

    def check_rows(actual, expected):
        assert isinstance(actual, RaggedBatch)
        assert [item.dtype for item in actual] == [dtype] * len(expected)
        assert [item.tolist() for item in actual] == [
            [[value] for value in item] for item in expected
        ]

    check_rows(
        buffer.get(slice(-2, 3), neg_index_as_lookback=True, fill=start + 4),
        [[start + 4], [start], [], [start + 1, start + 2], [start + 4]],
    )
    check_rows(
        buffer.get(slice(-3, 3, 2), neg_index_as_lookback=True, fill=0),
        [[0], [start], [start + 1, start + 2]],
    )
    check_rows(
        buffer.get(slice(3, -3, -2), neg_index_as_lookback=True, fill=0),
        [[0], [start + 1, start + 2], [start]],
    )
    check_rows(buffer.get(slice(9, 11), fill=0), [[0], [0]])
    check_rows(
        buffer.get([-2, 0, 9], neg_index_as_lookback=True, fill=0), [[0], [], [0]]
    )
    assert isinstance(buffer.get(9, fill=0), RaggedArray)
    check_rows(buffer.get([]), [])

    buffer.set(row(start + 5, start + 6), at_indices=0)
    buffer.set(RaggedBatch([row(), row(start + 7)]), at_indices=slice(0, 2))
    buffer.set(
        [row(start + 8), row(), row(start + 9)],
        at_indices=slice(1, -2, -1),
        neg_index_as_lookback=True,
    )
    check_rows(buffer.data, [[start + 9], [], [start + 8]])
    with pytest.raises(IndexError):
        buffer.set([row(), row(start + 11)], at_indices=slice(0, 1))
    with pytest.raises(IndexError):
        buffer.set([row(start + 11), row()], at_indices=[0, 99])
    check_rows(buffer.data, [[start + 9], [], [start + 8]])

    buffer.extend([row(), row(start + 12, start + 13)])
    buffer.extend([])
    assert buffer.lookback == 1 and len(buffer) == 4
    expected = [[], [start + 8], [], [start + 12, start + 13]]
    check_rows(buffer.get(), expected)
    check_rows(convert_to_numpy(convert_to_torch_tensor(buffer.get())), expected)


def test_finalized_nested_ragged_rows():
    sequence = gym.spaces.Sequence(
        gym.spaces.Box(-100, 100, shape=(), dtype=np.int16), stack=True
    )
    space = gym.spaces.Dict(pair=gym.spaces.Tuple((sequence, gym.spaces.Discrete(8))))

    def sample(values, counter):
        return {"pair": (np.asarray(values, dtype=np.int16), counter)}

    buffer = InfiniteLookbackBuffer(
        data={"pair": (RaggedBatch([sample([1], 1)["pair"][0]]), np.array([1]))},
        space=space,
    )
    buffer.extend([sample([], 2), sample([3, 4], 3)])
    buffer.set([sample([6, 7, 8], 4), sample([], 5)], at_indices=slice(1, 3))
    buffer.set(
        {"pair": (RaggedBatch([sample([], 0)["pair"][0]]), np.array([6]))},
        at_indices=[0],
    )
    rows, counters = buffer.get(slice(-4, 4), fill=0)["pair"]
    assert isinstance(rows, RaggedBatch)
    assert [row.tolist() for row in rows] == [[0], [], [6, 7, 8], [], [0]]
    np.testing.assert_array_equal(counters, [0, 6, 4, 5, 0])
    assert buffer.get(3, _add_last_ts_value=sample([9, 10], 7))["pair"][0].tolist() == [
        9,
        10,
    ]
    assert len(buffer) == 3


def test_finalized_graph_lookback_retains_tuple_batches():
    space = gym.spaces.Graph(
        node_space=gym.spaces.Box(-1, 1, shape=(1,)),
        edge_space=gym.spaces.Box(-1, 1, shape=(1,)),
    )
    first, second, third = (space.sample(num_nodes=n) for n in (2, 3, 4))
    buffer = InfiniteLookbackBuffer([first, second], lookback=1, space=space)
    buffer.finalize()
    buffer.extend([third])
    assert buffer.get(-1, neg_index_as_lookback=True)[0] is first
    filled = buffer.get(slice(-2, 3), neg_index_as_lookback=True, fill=0.0)
    assert isinstance(filled, tuple) and len(filled) == 5
    assert filled[1] is first and filled[2] is second and filled[3] is third
    assert all(isinstance(graph, gym.spaces.GraphInstance) for graph in filled)


@pytest.mark.parametrize("dtype,value", [(np.uint64, 2**63 + 7), (np.int16, 7)])
@pytest.mark.parametrize("vector", [False, True])
def test_spaceless_nested_episode_fill(dtype, value, vector):
    fixed = np.array([value, value + 1], dtype=dtype) if vector else dtype(value)
    episode = SingleAgentEpisode(
        observations=[0, 1],
        actions=[0],
        rewards=[0.0],
        len_lookback_buffer=0,
        extra_model_outputs={
            "mixed": [
                {
                    "ragged": np.array([], dtype=dtype).view(RaggedArray),
                    "fixed": fixed,
                }
            ]
        },
    ).to_numpy()
    for indices, positions in [(slice(-2, 2), [None, 0, None]), ([0, 1], [0, None])]:
        actual = episode.get_extra_model_outputs("mixed", indices, fill=0)
        assert actual["fixed"].dtype == dtype
        assert actual["fixed"].shape == (len(positions), *((2,) if vector else ()))
        for row, position in zip(actual["fixed"], positions):
            expected = (
                fixed if position == 0 else np.zeros(np.shape(fixed), dtype=dtype)
            )
            assert np.asarray(row).tolist() == np.asarray(expected).tolist()
        assert all(row.dtype == dtype for row in actual["ragged"])
    filled = episode.get_extra_model_outputs("mixed", 1, fill=0)["fixed"]
    assert np.asarray(filled).dtype == dtype
    assert np.shape(filled) == np.shape(fixed)
    assert (
        np.asarray(filled).tolist() == np.zeros(np.shape(fixed), dtype=dtype).tolist()
    )


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main(["-v", __file__]))
