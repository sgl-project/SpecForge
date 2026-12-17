import unittest
from unittest import mock

from specforge.inference.prefix_cache import (
    PrefixCacheAutoPlan,
    auto_prefix_cache_modes,
    server_prefix_geometry,
)


def _prompts(rows):
    return [{"payload": {"input_ids": ids}} for ids in rows]


def _server(page_size=4, replicas=1, capacity=65536):
    return {
        "internal_states": [
            {
                "spec_capture_prefix_page_size": page_size,
                "spec_capture_prefix_capacity_tokens": capacity,
            }
            for _ in range(replicas)
        ]
    }


class TestAutoPrefixCache(unittest.TestCase):
    def test_auto_uses_complete_pages_including_after_replica_split(self):
        info = _server(replicas=2)
        common = [[1, 2, 3, 4, token] for token in range(10, 26)]
        short = [[1, 2, 3, 4] for _ in common]
        random_rows = [[token, 2, 3, 4, 5] for token in range(10, 26)]
        self.assertEqual(
            auto_prefix_cache_modes(
                _prompts(common), [info], lease=2, seed=0, server_urls=["http://a"]
            ),
            [True],
        )
        for rows in (short, random_rows):
            self.assertEqual(
                auto_prefix_cache_modes(
                    _prompts(rows), [info], lease=2, seed=0, server_urls=["http://a"]
                ),
                [False],
            )

    def test_auto_falls_back_for_unavailable_or_incompatible_servers(self):
        infos = [
            _server(),
            {"internal_states": [{}]},
            None,
            {
                "internal_states": [
                    {
                        "spec_capture_prefix_page_size": 4,
                        "spec_capture_prefix_capacity_tokens": 64,
                    },
                    {
                        "spec_capture_prefix_page_size": 8,
                        "spec_capture_prefix_capacity_tokens": 64,
                    },
                ]
            },
        ]
        self.assertEqual(server_prefix_geometry(None), (0, 1, 0))
        self.assertEqual(server_prefix_geometry(infos[3]), (0, 2, 0))
        prompts = _prompts([[1, 2, 3, 4, token] for token in range(40)])
        self.assertEqual(
            auto_prefix_cache_modes(prompts, infos, lease=2, seed=0),
            [True, False, False, False],
        )

    def test_auto_reads_at_most_512_prepared_prompts(self):
        prompts = mock.MagicMock()
        prompts.__len__.return_value = 10000
        prompts.__getitem__.return_value = {"payload": {"input_ids": [1, 2, 3, 4, 5]}}
        auto_prefix_cache_modes(prompts, [_server()], lease=8, seed=0)
        self.assertEqual(prompts.__getitem__.call_count, 512)

    def test_auto_accounts_for_usable_hidden_capacity_and_validates_plan(self):
        infos = [_server(capacity=3), _server(capacity=4), _server()]
        prompts = _prompts([list(range(100)) + [token] for token in range(36)])
        self.assertEqual(
            auto_prefix_cache_modes(prompts, infos, lease=2, seed=0),
            [False, False, True],
        )
        with self.assertRaisesRegex(ValueError, "invalid endpoint"):
            PrefixCacheAutoPlan(
                sampled_token_ids=(), endpoint=1, num_endpoints=1, lease=1
            )
        with self.assertRaisesRegex(ValueError, "lease must be >= 1"):
            PrefixCacheAutoPlan(
                sampled_token_ids=(), endpoint=0, num_endpoints=1, lease=0
            )


if __name__ == "__main__":
    unittest.main()
