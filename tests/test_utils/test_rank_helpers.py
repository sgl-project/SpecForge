"""Rank-0 print helpers work in a single process without a process group."""

import argparse
import contextlib
import io
import unittest
from unittest import mock

import torch.distributed as dist

from specforge.utils import print_args_with_dots, print_on_rank0


class RankHelpersWithoutProcessGroupTest(unittest.TestCase):
    def setUp(self):
        if dist.is_available() and dist.is_initialized():
            self.skipTest("a process group is already initialized")

    def test_print_args_with_dots(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            print_args_with_dots(argparse.Namespace(batch_size=32))
        self.assertIn("batch_size", out.getvalue())
        self.assertIn("32", out.getvalue())

    def test_print_on_rank0(self):
        with mock.patch("specforge.utils.logger") as logger:
            print_on_rank0("hello")
        logger.info.assert_called_once_with("hello")


if __name__ == "__main__":
    unittest.main(verbosity=2)
