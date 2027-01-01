import unittest
from unittest.mock import patch

import bench


class BatchLengthTests(unittest.TestCase):
    def run_batch(self, counts):
        responses = [(count, 40) for count in counts]
        with patch.object(bench, "one_request", side_effect=responses):
            return bench.timed_batch("unused", "", "test", "prompt", 128, len(counts), 10)

    def test_all_streams_match(self):
        _, prompt, completion = self.run_batch([128, 128])
        self.assertEqual((prompt, completion), (40, 128))

    def test_mixed_lengths(self):
        for bad in (127, 129):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(RuntimeError, "server returned %d" % bad):
                    self.run_batch([128, bad])

    def test_missing_usage(self):
        with self.assertRaisesRegex(RuntimeError, "only 1 of 2"):
            self.run_batch([128, None])
