"""Configuration interface shared by architecture specs, with no model hooks."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

from .block import BlockProtocol
from .mtp_conditioning import MTPConditioningSpec


@dataclass(frozen=True, kw_only=True)
class ArchitectureSpec(ABC):
    @property
    @abstractmethod
    def protocol(self) -> BlockProtocol | None:
        """Return the fixed block protocol, or None for a step-based architecture."""

    @property
    def mtp_conditioning(self) -> MTPConditioningSpec | None:
        """Return active native-MTP T1 conditioning, or None when disabled."""
        return None

    def attention_input_width(self, hidden_size: int, layer_index: int) -> int:
        """Width consumed by attention at this layer, after architecture fusion."""
        return hidden_size

    @classmethod
    def absent_field_defaults(cls) -> Mapping[str, object]:
        """Optional spec_config fields filled on YAML parse or older artifacts."""
        return {}

    @classmethod
    def fill_absent_fields(cls, spec: Mapping) -> dict:
        """Return spec_config with omitted optional fields filled."""
        updated = dict(spec)
        for name, default in cls.absent_field_defaults().items():
            if name not in updated:
                updated[name] = default
        return updated

    @abstractmethod
    def validate_target(self, target: Mapping) -> None:
        """Check this architecture's target-derived fields against the text config."""
