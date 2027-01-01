"""Validated FCGEC data adapter for the isolated v2 research pipeline.

The corpus is downloaded by the researcher from its official source; this project
never bundles or redistributes the restricted dataset.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


class FCGECDataError(ValueError):
    """Raised when FCGEC data or an edit operation is malformed."""


@dataclass(frozen=True)
class CorrectionExample:
    """One source sentence and one human-annotated corrected reference."""

    source_id: str
    reference_index: int
    sentence: str
    corrected_sentence: str


def _label_text(value: Any, *, field: str) -> str:
    if isinstance(value, str):
        result = value
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        result = "".join(value)
    else:
        raise FCGECDataError(f"{field} must be a string or a list of strings.")
    if not result:
        raise FCGECDataError(f"{field} must not be empty.")
    return result


def _positions(values: Any, *, field: str, length: int) -> list[int]:
    if not isinstance(values, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in values
    ):
        raise FCGECDataError(f"{field} must be a list of integer positions.")
    if len(set(values)) != len(values):
        raise FCGECDataError(f"{field} contains duplicate positions.")
    if any(item < 0 or item >= length for item in values):
        raise FCGECDataError(f"{field} contains an out-of-range position.")
    return values


def apply_reference_operation(sentence: str, operation: dict[str, Any]) -> str:
    """Apply one documented FCGEC character-level reference operation.

    FCGEC documents Switch, Delete, Insert and Modify as alternative operation
    forms. Mixed-key operations are rejected rather than guessed or misaligned.
    Insert positions follow the dataset example: pos=1 inserts after character 1.
    """
    if not isinstance(sentence, str) or not sentence:
        raise FCGECDataError("The source sentence must be a non-empty string.")
    if not isinstance(operation, dict) or len(operation) != 1:
        raise FCGECDataError("Each reference must contain exactly one operation.")
    kind, payload = next(iter(operation.items()))
    chars = list(sentence)

    if kind == "Switch":
        if not isinstance(payload, list) or len(payload) != len(chars):
            raise FCGECDataError("Switch must be a full-length character permutation.")
        if not all(isinstance(i, int) and not isinstance(i, bool) for i in payload):
            raise FCGECDataError("Switch indices must be integers.")
        if sorted(payload) != list(range(len(chars))):
            raise FCGECDataError("Switch indices must form a valid permutation.")
        return "".join(chars[index] for index in payload)

    if kind == "Delete":
        indexes = set(_positions(payload, field="Delete", length=len(chars)))
        return "".join(char for index, char in enumerate(chars) if index not in indexes)

    if kind == "Insert":
        if not isinstance(payload, list):
            raise FCGECDataError("Insert must be a list of edit objects.")
        edits: dict[int, list[str]] = {}
        for edit in payload:
            if not isinstance(edit, dict) or "pos" not in edit or "label" not in edit:
                raise FCGECDataError("Each Insert edit needs pos and label.")
            pos = edit["pos"]
            if not isinstance(pos, int) or isinstance(pos, bool) or not -1 <= pos < len(chars):
                raise FCGECDataError("Insert position is outside the source sentence.")
            edits.setdefault(pos + 1, []).extend(
                list(_label_text(edit["label"], field="Insert label"))
            )
        output: list[str] = []
        for index in range(len(chars) + 1):
            output.extend(edits.get(index, []))
            if index < len(chars):
                output.append(chars[index])
        return "".join(output)

    if kind == "Modify":
        if not isinstance(payload, list):
            raise FCGECDataError("Modify must be a list of edit objects.")
        replacements: dict[int, str] = {}
        for edit in payload:
            if not isinstance(edit, dict) or "pos" not in edit or "label" not in edit:
                raise FCGECDataError("Each Modify edit needs pos and label.")
            pos = edit["pos"]
            if not isinstance(pos, int) or isinstance(pos, bool) or not 0 <= pos < len(chars):
                raise FCGECDataError("Modify position is outside the source sentence.")
            if pos in replacements:
                raise FCGECDataError("Modify contains duplicate positions.")
            replacements[pos] = _label_text(edit["label"], field="Modify label")
        return "".join(replacements.get(index, char) for index, char in enumerate(chars))

    raise FCGECDataError(f"Unsupported FCGEC operation: {kind!r}.")


def load_fcgec_file(path: Path) -> list[CorrectionExample]:
    """Load a local official FCGEC train/validation JSON file.

    Use FCGEC_train_filtered.json for training to reduce documented overlap with
    validation and test. Test JSON intentionally has no correction annotations.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FCGECDataError(f"Could not read FCGEC JSON at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise FCGECDataError("FCGEC root must be a JSON object keyed by sentence ID.")

    examples: list[CorrectionExample] = []
    for source_id, record in payload.items():
        if not isinstance(record, dict) or "sentence" not in record:
            raise FCGECDataError(f"Record {source_id!r} has no sentence.")
        sentence = _label_text(record["sentence"], field=f"{source_id}.sentence")
        if "operation" not in record:
            raise FCGECDataError(
                f"Record {source_id!r} has no operation annotations; test data "
                "cannot be used as supervised correction data."
            )
        operations = record["operation"]
        if not isinstance(operations, list):
            raise FCGECDataError(f"Record {source_id!r} operation must be a list.")
        for reference_index, operation in enumerate(operations):
            corrected = apply_reference_operation(sentence, operation)
            examples.append(
                CorrectionExample(
                    source_id=str(source_id),
                    reference_index=reference_index,
                    sentence=sentence,
                    corrected_sentence=corrected,
                )
            )
    if not examples:
        raise FCGECDataError(f"{path} contains no annotated correction references.")
    return examples


def split_by_source_id(
    examples: Iterable[CorrectionExample],
) -> dict[str, list[CorrectionExample]]:
    """Group references by original source ID to prevent reference-level leakage."""
    grouped: dict[str, list[CorrectionExample]] = {}
    for example in examples:
        grouped.setdefault(example.source_id, []).append(example)
    return grouped
