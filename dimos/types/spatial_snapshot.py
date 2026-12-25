# Copyright 2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared RPC result types for spatial memory and web clients."""
from typing import TypedDict

from typing_extensions import NotRequired


class Position(TypedDict):
    x: float
    y: float
    z: float


class MemoryRecord(TypedDict):
    id: str
    timestamp: float
    coordinate_frame: str
    position: Position
    thumbnail: str | None
    similarity: float | None
    label: str | None


class MemoryLocation(TypedDict):
    id: str
    name: str
    observation_verified: NotRequired[bool]
    yaw_rad: NotRequired[float | None]
    position: Position
    coordinate_frame: str
    timestamp: float


class MemorySnapshot(TypedDict):
    stats: dict[str, int]
    records: list[MemoryRecord]
    locations: list[MemoryLocation]
