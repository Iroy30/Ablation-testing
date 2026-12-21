"""Unified diff parser and isolated component patch exporter."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from ablation_kit.models import ChangedLine, DiffHunk

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def parse_unified_diff(diff_text: str) -> tuple[list[DiffHunk], list[ChangedLine]]:
    """Parse a unified git diff into DiffHunk and ChangedLine lists."""
    hunks: list[DiffHunk] = []
    all_changed: list[ChangedLine] = []

    current_file: str | None = None
    hunk_counter_by_file: dict[str, int] = {}
    current_hunk: DiffHunk | None = None
    old_line = 0
    new_line = 0

    for patch_line_no, raw in enumerate(diff_text.splitlines(), start=1):
        if raw.startswith("diff --git "):
            if current_hunk is not None:
                hunks.append(current_hunk)
                current_hunk = None
            parts = raw.split(" b/")
            current_file = parts[-1].strip()
            hunk_counter_by_file.setdefault(current_file, 0)
            continue

        if raw.startswith(("--- ", "+++ ", "index ", "new file mode ", "deleted file mode ", "similarity index ", "rename ")):
            continue

        if raw.startswith("@@ "):
            if current_hunk is not None:
                hunks.append(current_hunk)
            assert current_file is not None, f"Hunk before file header at line {patch_line_no}"
            m = HUNK_RE.match(raw)
            if not m:
                raise ValueError(f"Malformed hunk header at line {patch_line_no}: {raw}")
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            func_ctx = m.group(5).strip()

            hidx = hunk_counter_by_file[current_file]
            hunk_counter_by_file[current_file] = hidx + 1
            current_hunk = DiffHunk(
                file_path=current_file,
                hunk_index=hidx,
                patch_start_line=patch_line_no,
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                function_context=func_ctx,
                raw_lines=[raw],
            )
            old_line = old_start
            new_line = new_start
            continue

        if current_hunk is None:
            continue

        current_hunk.raw_lines.append(raw)
        if raw.startswith("+"):
            cl = ChangedLine(
                file_path=current_hunk.file_path,
                hunk_index=current_hunk.hunk_index,
                patch_line=patch_line_no,
                kind="+",
                old_line=None,
                new_line=new_line,
                function_context=current_hunk.function_context,
                content=raw[1:],
            )
            current_hunk.changed_lines.append(cl)
            all_changed.append(cl)
            new_line += 1
        elif raw.startswith("-"):
            cl = ChangedLine(
                file_path=current_hunk.file_path,
                hunk_index=current_hunk.hunk_index,
                patch_line=patch_line_no,
                kind="-",
                old_line=old_line,
                new_line=None,
                function_context=current_hunk.function_context,
                content=raw[1:],
            )
            current_hunk.changed_lines.append(cl)
            all_changed.append(cl)
            old_line += 1
        elif raw.startswith(" "):
            old_line += 1
            new_line += 1
        elif raw.startswith("\\ No newline"):
            continue

    if current_hunk is not None:
        hunks.append(current_hunk)

    return hunks, all_changed


def parse_diff_file(patch_path: Path) -> tuple[list[DiffHunk], list[ChangedLine]]:
    """Read and parse a unified diff file."""
    return parse_unified_diff(patch_path.read_text(encoding="utf-8"))


def export_isolated_patch(
    diff_text: str,
    selected_line_uids: Iterable[str],
) -> str:
    """Export a clean unified patch containing only the changed lines belonging to one component.

    Lines belonging to other components within a shared hunk are converted back to base state:
    - Foreign '+' lines are omitted.
    - Foreign '-' lines are kept as context (' ').
    """
    selected = set(selected_line_uids)
    lines = diff_text.splitlines()
    out_files: list[str] = []

    file_blocks: list[tuple[str, list[str], list[tuple[int, list[str]]]]] = []
    cur_file: str | None = None
    cur_headers: list[str] = []
    cur_hunks: list[tuple[int, list[str]]] = []
    cur_hunk_start: int | None = None
    cur_hunk_lines: list[str] = []

    for lineno, raw in enumerate(lines, start=1):
        if raw.startswith("diff --git "):
            if cur_file is not None:
                if cur_hunk_lines and cur_hunk_start is not None:
                    cur_hunks.append((cur_hunk_start, cur_hunk_lines))
                file_blocks.append((cur_file, cur_headers, cur_hunks))
            cur_file = raw.split(" b/")[-1].strip()
            cur_headers = [raw]
            cur_hunks = []
            cur_hunk_start = None
            cur_hunk_lines = []
        elif raw.startswith("@@ "):
            if cur_hunk_lines and cur_hunk_start is not None:
                cur_hunks.append((cur_hunk_start, cur_hunk_lines))
            cur_hunk_start = lineno
            cur_hunk_lines = [raw]
        elif cur_hunk_start is None:
            cur_headers.append(raw)
        else:
            cur_hunk_lines.append(raw)

    if cur_file is not None:
        if cur_hunk_lines and cur_hunk_start is not None:
            cur_hunks.append((cur_hunk_start, cur_hunk_lines))
        file_blocks.append((cur_file, cur_headers, cur_hunks))

    for file_path, headers, hunks in file_blocks:
        emitted_hunks: list[str] = []
        is_new_file = any(h.startswith("new file mode ") for h in headers)
        cumulative_delta = 0

        for hunk_start, hunk_lines in hunks:
            header = hunk_lines[0]
            m = HUNK_RE.match(header)
            if not m:
                continue
            old_start = int(m.group(1))
            func_ctx = m.group(5)

            body: list[str] = []
            has_selected = False
            old_count = 0
            new_count = 0

            for offset, raw in enumerate(hunk_lines[1:], start=1):
                patch_lineno = hunk_start + offset
                if raw.startswith("+"):
                    uid = f"{file_path}:L{patch_lineno}:+"
                    if uid in selected:
                        body.append(raw)
                        new_count += 1
                        has_selected = True
                elif raw.startswith("-"):
                    uid = f"{file_path}:L{patch_lineno}:-"
                    if uid in selected:
                        body.append(raw)
                        old_count += 1
                        has_selected = True
                    else:
                        body.append(" " + raw[1:])
                        old_count += 1
                        new_count += 1
                elif raw.startswith(" "):
                    body.append(raw)
                    old_count += 1
                    new_count += 1
                elif raw.startswith("\\"):
                    body.append(raw)

            if not has_selected:
                continue

            new_start = 1 if (is_new_file and old_start == 0) else max(1, old_start + cumulative_delta)
            if old_start == 0 and old_count == 0:
                old_spec = "0,0"
            else:
                old_spec = f"{old_start},{old_count}"
            new_spec = f"{new_start},{new_count}"
            emitted_hunks.append(f"@@ -{old_spec} +{new_spec} @@{func_ctx}\n" + "\n".join(body))
            cumulative_delta += new_count - old_count

        if emitted_hunks:
            out_files.append("\n".join(headers) + "\n" + "\n".join(emitted_hunks))

    return ("\n".join(out_files) + "\n") if out_files else ""
