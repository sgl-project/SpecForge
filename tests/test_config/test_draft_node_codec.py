"""Nested configuration decoding is independent of model architecture schemas."""

import unittest
from dataclasses import dataclass

from specforge.config.draft.codec.nodes import (
    decode_node,
    encode_node,
    fill_absent_node_defaults,
)


@dataclass(frozen=True)
class Router:
    top_k: int


@dataclass(frozen=True)
class NestedSettings:
    router: Router
    scales: tuple[float, ...]
    enabled: bool
    label: str | None


class NodeCodecTest(unittest.TestCase):
    def test_nested_round_trip(self):
        payload = dict(router={"top_k": 2}, scales=[0.5, 1.0], enabled=True, label=None)
        node = decode_node(NestedSettings, payload, "settings")
        self.assertEqual(node, NestedSettings(Router(2), (0.5, 1.0), True, None))
        self.assertEqual(encode_node(node), payload)

    def test_nested_errors_keep_the_field_path(self):
        for router, message in (
            ({}, "settings.router: missing fields"),
            ({"top_k": 2, "extra": 1}, "settings.router: unknown fields"),
            ({"top_k": True}, "settings.router.top_k: expected"),
        ):
            with (
                self.subTest(router=router),
                self.assertRaisesRegex(ValueError, message),
            ):
                decode_node(
                    NestedSettings,
                    dict(router=router, scales=[1.0], enabled=True, label="test"),
                    "settings",
                )

    def test_mutable_nested_nodes_are_rejected(self):
        @dataclass
        class MutableRouter:
            top_k: int

        @dataclass(frozen=True)
        class Settings:
            router: MutableRouter

        with self.assertRaisesRegex(ValueError, r"settings\.router: unhashable"):
            decode_node(Settings, {"router": {"top_k": 2}}, "settings")

    def test_absent_defaults_fill_nested_optional_and_tuple_nodes(self):
        @dataclass(frozen=True)
        class Route:
            top_k: int
            scale: float

            @classmethod
            def absent_field_defaults(cls):
                return {"scale": 1.0}

        @dataclass(frozen=True)
        class Routes:
            first: Route
            spare: Route | None
            rest: tuple[Route, ...]

        older = dict(first={"top_k": 1}, spare=None, rest=[{"top_k": 2}, {"top_k": 3}])
        with self.assertRaisesRegex(ValueError, "missing fields"):
            decode_node(Routes, older, "routes")
        filled = fill_absent_node_defaults(Routes, older)
        node = decode_node(Routes, filled, "routes")
        self.assertEqual(
            node, Routes(Route(1, 1.0), None, (Route(2, 1.0), Route(3, 1.0)))
        )
        self.assertEqual(filled, encode_node(node))


if __name__ == "__main__":
    unittest.main()
