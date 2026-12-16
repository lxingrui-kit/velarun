"""Generic dataset/task data interface protocol and registry.

Task projects (e.g. custom benchmarks, SFT pipelines, evaluation suites) implement
`TaskDataInterface` to plug datasets, prompt formatting, answer extraction,
and scoring into `velarun` pipelines without coupling domain data logic
into the runtime platform.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class TaskDataInterface(Protocol):
    """Contract between `velarun` workflows and task-specific datasets."""

    name: str

    def split_names(self) -> tuple[str, ...]:
        """Return available dataset splits (e.g. `('train', 'val', 'test')`)."""
        ...

    def load_split(self, split: str) -> list[dict[str, Any]]:
        """Load rows for `split`. Each row should include a stable identifier."""
        ...

    def format_prompt(self, item: dict[str, Any]) -> str:
        """Render a single dataset row into a model prompt."""
        ...

    def extract_answer(self, raw_output: str) -> str:
        """Extract canonical predicted answer string from raw model output."""
        ...

    def score(self, pred: str, gold: str) -> bool:
        """Return True if extracted prediction `pred` matches reference `gold`."""
        ...

    def signature(self, split: str, **kwargs: Any) -> str:
        """Return a stable cache/resume signature covering split & prompt config."""
        ...


class DatasetRegistry:
    """Thread-unsafe simple registry mapping dataset names to `TaskDataInterface` providers."""

    def __init__(self) -> None:
        self._items: dict[str, TaskDataInterface] = {}

    def register(self, dataset: TaskDataInterface, *, overwrite: bool = False) -> TaskDataInterface:
        key = str(getattr(dataset, "name", "") or "").strip()
        if not key:
            raise ValueError("Dataset provider must define a non-empty `.name`")
        if key in self._items and not overwrite:
            raise KeyError(f"Dataset already registered: {key!r}")
        self._items[key] = dataset
        return dataset

    def unregister(self, name: str) -> None:
        self._items.pop(name, None)

    def get(self, name: str) -> TaskDataInterface:
        if name not in self._items:
            raise KeyError(f"Unknown dataset: {name!r} (registered: {sorted(self._items)})")
        return self._items[name]

    def has(self, name: str) -> bool:
        return name in self._items

    def names(self) -> list[str]:
        return sorted(self._items)

    def clear(self) -> None:
        self._items.clear()
