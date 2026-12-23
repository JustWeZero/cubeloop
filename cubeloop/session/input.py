from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cubeloop.providers.base import Message, UserMessage

InputMode = Literal["steer", "follow_up"]
InputStatus = Literal["queued", "committed", "cancelled", "closed"]
InputDurability = Literal["memory", "checkpoint"]


@dataclass(frozen=True)
class InputEnvelope:
    input_id: str
    message: Message
    mode: InputMode
    source: str | None = None

    def to_message(self, run_id: str | None) -> Message:
        message = self.message.model_copy(deep=True)
        if message.run_id is not None and message.run_id != run_id:
            raise ValueError("input belongs to another run")
        message.run_id = run_id
        metadata = message.metadata
        metadata["input_id"] = self.input_id
        metadata["input_mode"] = self.mode
        if self.source is None:
            metadata["steer_id"] = self.input_id
        else:
            if (
                not self.source
                or not isinstance(message, UserMessage)
                or self.mode != "steer"
            ):
                raise ValueError(
                    "internal input requires a source and a user-role steer"
                )
            metadata.pop("steer_id", None)
            metadata["synthetic"] = True
            metadata["synthetic_source"] = self.source
        return message


@dataclass(frozen=True)
class InputReceipt:
    input_id: str
    status: InputStatus
    durability: InputDurability | None = None
