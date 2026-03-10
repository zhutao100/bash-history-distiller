from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shlex
import subprocess
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Iterable

_TIMESTAMP_RE = re.compile(r"^#(?P<epoch>\d{9,})$")
_TM_PATH_RE = re.compile(r"/(\d{4}-\d{2}-\d{2})-(\d{6})\.previous/")
_LONG_ID_RE = re.compile(r"^(?:[0-9a-f]{8,}|[A-Za-z0-9_-]{16,})$")
_URL_RE = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)
_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")
_BULLET_RE = re.compile(r"^\s*[-*]\s+")
_ONLY_QUOTES_RE = re.compile(r"^[\s'\"]+$")
_SHELL_OP_RE = re.compile(r"[|&;<>(){}$`\\]")
_MATCHING_TOKEN_RE = re.compile(r"looking for matching `(?P<token>.)'")
_BLOCK_EOF_RE = re.compile(r"unexpected end of file from `(?P<keyword>[^']+)' command")
_ENV_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_NOTE_PREFIX_RE = re.compile(r"^[A-Z][A-Za-z0-9_ /-]{0,31}:\s")
_PROGRESS_RE = re.compile(
    r"^\[[=>#* .:-]{8,}\]\s+\d+%(?:\s+\d+/\d+)?(?:\s+ETA\b.*)?$",
    re.IGNORECASE,
)
_PURE_VERSION_RE = re.compile(r"^v?\d+(?:\.\d+)+(?:[_-][A-Za-z0-9.]+)?$")
_VERSION_FRAGMENT_RE = re.compile(r"v?\d+(?:\.\d+){1,}(?:[_-][A-Za-z0-9.]+)?")
_VERBISH_TOKEN_RE = re.compile(r"^[a-z][a-z0-9._-]*$")
_INCOMPLETE_BUFFER_LINE_LIMIT = 512
_INCOMPLETE_BUFFER_CHAR_LIMIT = 65536
_TRIVIAL_COMMANDS = {
    "cd",
    "pwd",
    "ls",
    "la",
    "ll",
    "clear",
    "exit",
    "history",
    "jobs",
    "fg",
    "bg",
    "dirs",
    "popd",
    "pushd",
}
_COMMAND_WRAPPERS = {"builtin", "command", "env", "noglob", "sudo", "time"}
_LOW_VALUE_VERBS = {
    "checkout",
    "clean",
    "delete",
    "help",
    "info",
    "list",
    "ls",
    "prefix",
    "purge",
    "remove",
    "rm",
    "search",
    "show",
    "status",
    "switch",
    "uninstall",
    "use",
    "version",
    "versions",
    "which",
}
_LOW_VALUE_COMMANDS = {
    "ls",
    "man",
    "rm",
    "rmdir",
    "type",
    "unlink",
    "which",
    "whereis",
}
_IN_PLACE_FLAGS = {"--in-place"}


@dataclass(slots=True)
class DistillConfig:
    inputs: list[str]
    output_history: Path
    output_report_md: Path
    output_report_json: Path | None = None
    keep_recent_per_template: int = 3
    similarity_group_min_count: int = 6
    trivial_short_command_max_len: int = 16
    trivial_short_path_component_max_len: int = 12
    dry_run: bool = False


@dataclass(slots=True)
class SourceFile:
    path: Path
    anchor_epoch: int
    sort_key: tuple[int, str]


@dataclass(slots=True)
class HistoryEntry:
    source_path: str
    source_index: int
    raw_text: str
    normalized_text: str
    canonical_key: str
    template_key: str
    template_display: str
    operation_head_key: str | None
    operation_head_display: str | None
    family_key: str | None
    family_display: str | None
    scaffold_key: str | None
    scaffold_display: str | None
    supersession_key: str | None
    first_token: str
    token_count: int
    line_count: int
    has_shell_ops: bool
    timestamp_epoch: int | None
    anchor_epoch: int
    parse_status: str
    keep: bool = True
    drop_reason: str | None = None
    diagnostics: list[str] = field(default_factory=list)
    output_epoch: int | None = None
    similarity_group_display: str | None = None


@dataclass(slots=True)
class DistillResult:
    entries_kept: list[HistoryEntry]
    entries_dropped: list[HistoryEntry]
    report: dict


@dataclass(frozen=True, slots=True)
class ShellParseResult:
    status: str
    detail: str | None = None


def distill_history(config: DistillConfig) -> DistillResult:
    source_files = discover_history_files(config.inputs)
    if not source_files:
        raise FileNotFoundError("No history files matched the supplied inputs")

    raw_entries: list[HistoryEntry] = []
    for source_file in source_files:
        raw_entries.extend(parse_history_file(source_file))

    raw_entries.sort(
        key=lambda e: ((e.timestamp_epoch or e.anchor_epoch), e.source_path, e.source_index)
    )

    deduplicate_exact_entries(raw_entries)
    filter_low_value_entries(raw_entries, config)
    compress_similarity_groups(raw_entries, config)
    refine_corrections(raw_entries)
    assign_output_timestamps(raw_entries)

    kept = [entry for entry in raw_entries if entry.keep]
    dropped = [entry for entry in raw_entries if not entry.keep]

    report = build_report(source_files, raw_entries, kept, dropped, config)

    if not config.dry_run:
        write_history_file(config.output_history, kept)
        write_markdown_report(config.output_report_md, report)
        if config.output_report_json is not None:
            config.output_report_json.write_text(
                json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
            )

    return DistillResult(entries_kept=kept, entries_dropped=dropped, report=report)


def discover_history_files(inputs: Iterable[str]) -> list[SourceFile]:
    seen: set[Path] = set()
    source_files: list[SourceFile] = []

    for raw_input in inputs:
        expanded = os.path.expanduser(raw_input)
        matches = (
            [Path(match) for match in sorted(glob.glob(expanded, recursive=True))]
            if has_glob(expanded)
            else [Path(expanded)]
        )
        for match in matches:
            for candidate in expand_candidate(match):
                resolved = candidate.resolve()
                if resolved in seen or not resolved.is_file():
                    continue
                seen.add(resolved)
                anchor_epoch = infer_anchor_epoch(resolved)
                source_files.append(
                    SourceFile(
                        path=resolved,
                        anchor_epoch=anchor_epoch,
                        sort_key=(anchor_epoch, str(resolved)),
                    )
                )

    source_files.sort(key=lambda source: source.sort_key)
    return source_files


def has_glob(value: str) -> bool:
    return any(ch in value for ch in "*?[]")


def expand_candidate(path: Path) -> Iterable[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(candidate for candidate in path.rglob(".bash_history") if candidate.is_file())
    return []


def infer_anchor_epoch(path: Path) -> int:
    match = _TM_PATH_RE.search(path.as_posix())
    if match:
        date_part, time_part = match.groups()
        try:
            dt = datetime.strptime(f"{date_part}{time_part}", "%Y-%m-%d%H%M%S").replace(
                tzinfo=timezone.utc
            )
            return int(dt.timestamp())
        except ValueError:
            pass
    stat = path.stat()
    return int(stat.st_mtime)


def parse_history_file(source_file: SourceFile) -> list[HistoryEntry]:
    text = source_file.path.read_text(encoding="utf-8", errors="surrogateescape")
    lines = text.splitlines()

    if any(_TIMESTAMP_RE.match(line) for line in lines):
        parsed = parse_timestamped_entries(lines)
    else:
        parsed = parse_heuristic_entries(lines)

    entries: list[HistoryEntry] = []
    for idx, (timestamp_epoch, parse_status, raw_text) in enumerate(parsed):
        normalized_text = normalize_entry_text(raw_text)
        if not normalized_text:
            continue
        tokens = split_shell_tokens(normalized_text)
        first_token, token_count = inspect_tokens(tokens)
        template_key, template_display = build_template(tokens)
        line_count = normalized_text.count("\n") + 1
        has_shell_ops = bool(_SHELL_OP_RE.search(normalized_text))
        if line_count == 1 and not has_shell_ops:
            operation_head_key, operation_head_display, family_key, family_display = (
                build_low_value_operation_keys(tokens)
            )
            supersession_key = build_supersession_key(tokens)
        else:
            operation_head_key = None
            operation_head_display = None
            family_key = None
            family_display = None
            supersession_key = None
        scaffold_key, scaffold_display = build_command_scaffold(tokens)
        entries.append(
            HistoryEntry(
                source_path=str(source_file.path),
                source_index=idx,
                raw_text=raw_text,
                normalized_text=normalized_text,
                canonical_key=canonicalize_for_dedupe(normalized_text),
                template_key=template_key,
                template_display=template_display,
                operation_head_key=operation_head_key,
                operation_head_display=operation_head_display,
                family_key=family_key,
                family_display=family_display,
                scaffold_key=scaffold_key,
                scaffold_display=scaffold_display,
                supersession_key=supersession_key,
                first_token=first_token,
                token_count=token_count,
                line_count=line_count,
                has_shell_ops=has_shell_ops,
                timestamp_epoch=timestamp_epoch,
                anchor_epoch=source_file.anchor_epoch,
                parse_status=parse_status,
            )
        )
    return entries


def parse_timestamped_entries(lines: list[str]) -> list[tuple[int | None, str, str]]:
    entries: list[tuple[int | None, str, str]] = []
    current_lines: list[str] = []
    current_timestamp: int | None = None

    for line in lines:
        match = _TIMESTAMP_RE.match(line)
        if match:
            if current_lines:
                entries.append(
                    (
                        current_timestamp,
                        classify_parse_status("\n".join(current_lines)),
                        "\n".join(current_lines),
                    )
                )
                current_lines = []
            current_timestamp = int(match.group("epoch"))
            continue
        current_lines.append(line)

    if current_lines:
        entries.append(
            (
                current_timestamp,
                classify_parse_status("\n".join(current_lines)),
                "\n".join(current_lines),
            )
        )

    return entries


def parse_heuristic_entries(lines: list[str]) -> list[tuple[int | None, str, str]]:
    entries: list[tuple[int | None, str, str]] = []
    pending_lines = deque(lines)
    buffer: list[str] = []
    parse_cache: dict[str, ShellParseResult] = {}

    def inspect_parse(command_text: str) -> ShellParseResult:
        cached = parse_cache.get(command_text)
        if cached is not None:
            return cached
        result = analyze_parse_status(command_text)
        parse_cache[command_text] = result
        return result

    def requeue_resync_buffer(split_index: int) -> bool:
        if split_index < 1 or split_index >= len(buffer):
            return False
        entries.append((None, "incomplete", "\n".join(buffer[:split_index])))
        replay_lines = buffer[split_index:]
        buffer.clear()
        for replay_line in reversed(replay_lines):
            pending_lines.appendleft(replay_line)
        return True

    def attempt_incomplete_resync() -> bool:
        if len(buffer) < 2:
            return False
        if looks_like_continuation_fragment_line(buffer[0]):
            return requeue_resync_buffer(1)
        if not incomplete_buffer_needs_resync(buffer):
            return False
        split_index = find_incomplete_resync_split(
            buffer,
            inspect_parse,
        )
        if split_index is None:
            return False
        return requeue_resync_buffer(split_index)

    while pending_lines or buffer:
        if buffer and pending_lines:
            candidate = "\n".join(buffer)
            parse_result = inspect_parse(candidate)
            if should_split_before_appending_line(
                buffer,
                parse_result,
                pending_lines[0],
                inspect_parse,
            ):
                entries.append((None, "incomplete", candidate))
                buffer = []
                continue

        if not pending_lines:
            candidate = "\n".join(buffer)
            parse_result = inspect_parse(candidate)
            if parse_result.status == "incomplete" and parse_result.detail != "here_document":
                if attempt_incomplete_resync():
                    continue
            entries.append((None, "incomplete", candidate))
            break

        line = pending_lines.popleft()
        if not buffer and not line.strip():
            continue

        buffer.append(line)
        candidate = "\n".join(buffer)
        parse_result = inspect_parse(candidate)
        if parse_result.status == "incomplete":
            if parse_result.detail != "here_document":
                attempt_incomplete_resync()
            continue

        entries.append((None, parse_result.status, candidate))
        buffer = []

    return entries


def classify_parse_status(command_text: str) -> str:
    return analyze_parse_status(command_text).status


def analyze_parse_status(command_text: str) -> ShellParseResult:
    proc = subprocess.run(
        ["bash", "-n"],
        input=f"{command_text}\n",
        text=True,
        capture_output=True,
        check=False,
    )
    raw_stderr = proc.stderr or ""
    stderr = raw_stderr.lower()
    if "here-document" in stderr and "delimited by end-of-file" in stderr:
        return ShellParseResult(status="incomplete", detail="here_document")
    if proc.returncode == 0:
        return ShellParseResult(status="complete")

    matching_token = extract_matching_token(raw_stderr)
    if matching_token == "'":
        return ShellParseResult(status="incomplete", detail="unmatched_single_quote")
    if matching_token == '"':
        return ShellParseResult(status="incomplete", detail="unmatched_double_quote")
    if matching_token == "`":
        return ShellParseResult(status="incomplete", detail="unmatched_backtick")
    if matching_token == ")":
        return ShellParseResult(status="incomplete", detail="unmatched_rparen")

    block_match = _BLOCK_EOF_RE.search(stderr)
    if block_match:
        return ShellParseResult(
            status="incomplete", detail=f"shell_block:{block_match.group('keyword')}"
        )

    if (
        "unexpected eof" in stderr
        or "unexpected end of file" in stderr
        or "looking for matching" in stderr
    ):
        return ShellParseResult(status="incomplete", detail="unexpected_eof")
    return ShellParseResult(status="syntax_error")


def extract_matching_token(stderr: str) -> str | None:
    match = _MATCHING_TOKEN_RE.search(stderr)
    if match is None:
        return None
    return match.group("token")


def incomplete_buffer_needs_resync(buffer: list[str]) -> bool:
    return (
        len(buffer) >= _INCOMPLETE_BUFFER_LINE_LIMIT
        or sum(len(line) + 1 for line in buffer) >= _INCOMPLETE_BUFFER_CHAR_LIMIT
    )


def looks_like_continuation_fragment_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped[0] in {'"', "'", "`", ")", "}", "]", ";", "|", "&"}:
        return True
    return stripped in {"done", "else", "elif", "esac", "fi", "then"}


def should_split_before_appending_line(
    buffer: list[str],
    parse_result: ShellParseResult,
    next_line: str,
    inspect_parse: Callable[[str], ShellParseResult],
) -> bool:
    if len(buffer) != 1 or parse_result.status != "incomplete":
        return False
    if parse_result.detail not in {
        "unmatched_single_quote",
        "unmatched_double_quote",
        "unmatched_backtick",
    }:
        return False
    if not looks_like_top_level_history_line(next_line):
        return False
    return inspect_parse(next_line).status != "incomplete"


def looks_like_top_level_history_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if line[:1].isspace():
        return False
    if looks_like_continuation_fragment_line(line):
        return False

    try:
        tokens = shlex.split(stripped, posix=True)
    except ValueError:
        tokens = stripped.split()
    if not tokens:
        return False

    command_index = 0
    while command_index < len(tokens) and _ENV_ASSIGNMENT_RE.fullmatch(tokens[command_index]):
        command_index += 1
    if command_index >= len(tokens):
        return False

    command = tokens[command_index]
    if command.startswith("-"):
        return False
    if command.startswith(("./", "../", "/", "~/")) or "/" in command:
        return True
    if command.lower() == command:
        return True
    if any(token.startswith("-") for token in tokens[command_index + 1 :]):
        return True
    return any(ch.isdigit() for ch in command) or any(ch in command for ch in "-_.:@")


def find_incomplete_resync_split(
    buffer: list[str],
    inspect_parse: Callable[[str], ShellParseResult],
) -> int | None:
    if len(buffer) < 2:
        return None

    max_split_index = len(buffer) - 2
    if max_split_index < 1:
        return None

    for split_index in range(1, max_split_index + 1):
        suffix_text = "\n".join(buffer[split_index:])
        if inspect_parse(suffix_text).status == "incomplete":
            continue
        return split_index
    return None


def normalize_entry_text(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def canonicalize_for_dedupe(text: str) -> str:
    collapsed_blank_runs = re.sub(r"\n{3,}", "\n\n", text)
    return hashlib.sha256(
        collapsed_blank_runs.encode("utf-8", errors="surrogateescape")
    ).hexdigest()


def split_shell_tokens(text: str) -> list[str]:
    try:
        return shlex.split(text, posix=True)
    except ValueError:
        return text.replace("\n", " ").split()


def inspect_tokens(tokens: list[str]) -> tuple[str, int]:
    first = tokens[0] if tokens else ""
    return first, len(tokens)


def build_template(tokens: list[str]) -> tuple[str, str]:
    abstracted: list[str] = []
    for token in tokens:
        abstracted.append(abstract_token(token))
    if not abstracted:
        abstracted = ["<EMPTY>"]
    template = " ".join(abstracted)
    return template, template


def abstract_token(token: str) -> str:
    if token.startswith("--") and "=" in token:
        name, value = token.split("=", 1)
        return f"{name}={abstract_token(value)}"
    if token.startswith("-"):
        return token
    if _URL_RE.match(token):
        return "<URL>"
    if token.startswith("~") or token.startswith("/") or "/" in token:
        return "<PATH>"
    if _NUMBER_RE.match(token):
        return "<NUM>"
    if _PURE_VERSION_RE.fullmatch(token):
        return "<VER>"
    if _LONG_ID_RE.match(token):
        return "<ID>"
    if len(token) >= 24 and any(ch.isdigit() for ch in token):
        return "<ATOM>"
    if len(token) >= 40:
        return "<STR>"
    return token


def build_low_value_operation_keys(
    tokens: list[str],
) -> tuple[str | None, str | None, str | None, str | None]:
    command_name, command_head_tokens, tail_tokens = extract_command_head(tokens)
    if command_name is None:
        return None, None, None, None
    head_tokens, family_tail_tokens = select_low_value_operation_head(
        command_name,
        command_head_tokens,
        tail_tokens,
    )
    if head_tokens is None:
        return None, None, None, None

    operation_head = " ".join(head_tokens) if head_tokens else "<EMPTY>"
    family_tokens = list(head_tokens)
    for token in family_tail_tokens:
        if token.startswith("--") and "=" in token:
            name, value = token.split("=", 1)
            family_tokens.append(f"{name}={abstract_family_operand(value)}")
            continue
        if token.startswith("-"):
            family_tokens.append(token)
            continue
        family_tokens.append(abstract_family_operand(token))

    family = " ".join(family_tokens) if family_tokens else "<EMPTY>"
    return operation_head, operation_head, family, family


def build_command_scaffold(tokens: list[str]) -> tuple[str | None, str | None]:
    _, head_tokens, tail_tokens = extract_scaffold_head(tokens)
    if not head_tokens:
        return None, None
    if len(tokens) < 8:
        return None, None

    markers: list[str] = []
    seen_markers: set[str] = set()
    saw_positional = False
    for token in tail_tokens:
        marker = normalize_scaffold_marker(token)
        if marker is None:
            if token not in {"+", "{}"}:
                saw_positional = True
            continue
        if marker in seen_markers:
            continue
        seen_markers.add(marker)
        markers.append(marker)

    if len(markers) + int(saw_positional) < 3:
        return None, None

    scaffold_tokens = list(head_tokens)
    scaffold_tokens.extend(markers)
    if saw_positional:
        scaffold_tokens.append("<POS>")
    scaffold = " ".join(scaffold_tokens)
    return scaffold, scaffold


def extract_command_head(tokens: list[str]) -> tuple[str | None, list[str], list[str]]:
    index = 0
    while index < len(tokens) and _ENV_ASSIGNMENT_RE.fullmatch(tokens[index]):
        index += 1
    while index < len(tokens) and tokens[index] in _COMMAND_WRAPPERS:
        index += 1
    if index >= len(tokens):
        return None, [], []

    command_name = tokens[index]
    head_tokens = [command_name]
    index += 1

    if command_name in {"python", "python2", "python3"} and index + 1 < len(tokens):
        if tokens[index] == "-m":
            head_tokens.extend(tokens[index : index + 2])
            index += 2

    return command_name, head_tokens, tokens[index:]


def extract_scaffold_head(tokens: list[str]) -> tuple[str | None, list[str], list[str]]:
    command_name, command_head_tokens, tail_tokens = extract_command_head(tokens)
    if command_name is None:
        return None, [], []

    head_tokens = [normalize_command_token(command_head_tokens[0]), *command_head_tokens[1:]]
    scan_index = 0
    while scan_index < len(tail_tokens) and len(head_tokens) < 3:
        token = tail_tokens[scan_index]
        if token.startswith("-") or not looks_like_head_extension_token(token):
            break
        head_tokens.append(normalize_command_token(token))
        scan_index += 1

    return command_name, head_tokens, tail_tokens[scan_index:]


def normalize_command_token(token: str) -> str:
    if token.startswith("~") or token.startswith("/") or "/" in token:
        basename = Path(token).name
        if basename:
            return basename
    return token


def normalize_scaffold_marker(token: str) -> str | None:
    if token in {"|", "||", "&&", ";", ";;"}:
        return token
    if token == "--":
        return token
    if token.startswith("--"):
        return token.split("=", 1)[0]
    if token.startswith("-") and token != "-":
        return token
    return None


def select_low_value_operation_head(
    command_name: str,
    command_head_tokens: list[str],
    tail_tokens: list[str],
) -> tuple[list[str] | None, list[str]]:
    if command_name in _LOW_VALUE_COMMANDS:
        return command_head_tokens, tail_tokens
    if any(token in _IN_PLACE_FLAGS for token in tail_tokens):
        return command_head_tokens, tail_tokens
    if not tail_tokens or tail_tokens[0].startswith("-"):
        return None, tail_tokens

    head_tokens = list(command_head_tokens)
    scan_index = 0
    while scan_index < len(tail_tokens) and scan_index < 2:
        token = tail_tokens[scan_index]
        if token.startswith("-") or not looks_like_head_extension_token(token):
            return None, tail_tokens
        head_tokens.append(token)
        scan_index += 1
        if token in _LOW_VALUE_VERBS:
            return head_tokens, tail_tokens[scan_index:]

    return None, tail_tokens


def looks_like_head_extension_token(token: str) -> bool:
    if any(ch in token for ch in "*?[]"):
        return False
    if token in {".", ".."}:
        return False
    if token.startswith("~") or token.startswith("/") or "/" in token:
        return False
    if _URL_RE.match(token):
        return False
    if _NUMBER_RE.match(token):
        return False
    if _PURE_VERSION_RE.fullmatch(token):
        return False
    if _LONG_ID_RE.fullmatch(token):
        return False
    return _VERBISH_TOKEN_RE.fullmatch(token) is not None


def abstract_family_operand(token: str) -> str:
    abstracted = abstract_token(token)
    if abstracted != token:
        return abstracted
    if any(ch in token for ch in "*?[]"):
        return "<PATH>"
    if _VERSION_FRAGMENT_RE.search(token):
        return "<ARG>"
    return "<ARG>"


def build_supersession_key(tokens: list[str]) -> str | None:
    normalized_tokens = [normalize_version_fragments(token) for token in tokens]
    if normalized_tokens == tokens:
        return None
    if len(tokens) < 2:
        return None
    return " ".join(normalized_tokens)


def normalize_version_fragments(token: str) -> str:
    return _VERSION_FRAGMENT_RE.sub("<VER>", token)


def deduplicate_exact_entries(entries: list[HistoryEntry]) -> None:
    last_seen: dict[str, int] = {}
    for index, entry in enumerate(entries):
        last_seen[entry.canonical_key] = index

    for index, entry in enumerate(entries):
        if last_seen[entry.canonical_key] != index:
            entry.keep = False
            entry.drop_reason = "exact_duplicate_later_kept"


def filter_low_value_entries(entries: list[HistoryEntry], config: DistillConfig) -> None:
    for index, entry in enumerate(entries):
        if not entry.keep:
            continue

        if entry.parse_status == "syntax_error":
            entry.keep = False
            entry.drop_reason = "syntax_error"
            continue

        if entry.parse_status == "incomplete":
            entry.keep = False
            entry.drop_reason = "incomplete_fragment"
            continue

        stripped = entry.normalized_text.strip()
        first_line = stripped.splitlines()[0] if stripped else ""

        if _ONLY_QUOTES_RE.fullmatch(stripped):
            entry.keep = False
            entry.drop_reason = "orphan_quote_fragment"
            continue

        if looks_like_structured_data_fragment(entry):
            entry.keep = False
            entry.drop_reason = "structured_data_fragment"
            continue

        if looks_like_progress_output(entry):
            entry.keep = False
            entry.drop_reason = "terminal_output_fragment"
            continue

        if _BULLET_RE.match(first_line):
            entry.keep = False
            entry.drop_reason = "bullet_like_fragment"
            continue

        if looks_like_indented_text_fragment(entry):
            entry.keep = False
            entry.drop_reason = "apparent_fragment"
            continue

        if looks_like_trivial_daily_command(entry, config):
            entry.keep = False
            entry.drop_reason = "trivial_daily_command"
            continue

        if looks_like_multiline_commit_message(entry):
            entry.keep = False
            entry.drop_reason = "multiline_commit_message"
            continue

        if looks_like_fragmentary_text(entry):
            entry.keep = False
            entry.drop_reason = "apparent_fragment"
            continue


def looks_like_trivial_daily_command(entry: HistoryEntry, config: DistillConfig) -> bool:
    if entry.line_count != 1 or entry.has_shell_ops:
        return False
    if len(entry.normalized_text) > config.trivial_short_command_max_len:
        return False
    if entry.first_token not in _TRIVIAL_COMMANDS:
        return False

    try:
        tokens = shlex.split(entry.normalized_text, posix=True)
    except ValueError:
        tokens = entry.normalized_text.split()

    if len(tokens) <= 1:
        return True
    if entry.first_token == "cd":
        target = tokens[1] if len(tokens) > 1 else ""
        if target in {".", "..", "~/", "~"}:
            return True
        if "/" not in target and len(target) <= config.trivial_short_path_component_max_len:
            return True
    if entry.first_token in {"ls", "la", "ll"}:
        non_flags = [token for token in tokens[1:] if not token.startswith("-")]
        if not non_flags:
            return True
        return all(
            "/" not in token and len(token) <= config.trivial_short_path_component_max_len
            for token in non_flags
        )
    return len(tokens) <= 2


def looks_like_multiline_commit_message(entry: HistoryEntry) -> bool:
    if entry.line_count <= 1:
        return False
    lines = [line for line in entry.normalized_text.splitlines() if line.strip()]
    if not lines:
        return False

    first_line = lines[0].strip()
    if first_line in {'"', "'", "`"} and any(is_git_commit_line(line) for line in lines[1:]):
        return True
    if looks_like_note_style_text(first_line) and any(
        is_git_commit_line(line) for line in lines[1:]
    ):
        return True

    if not is_git_commitish_line(first_line):
        return False
    if any(looks_like_message_body_line(line) for line in lines[1:]):
        return True

    return is_git_commit_line(first_line) and ("-m" in first_line or "--message" in first_line)


def looks_like_fragmentary_text(entry: HistoryEntry) -> bool:
    stripped = entry.normalized_text.strip()
    if not stripped:
        return True
    if entry.line_count == 1 and len(stripped.split()) <= 6:
        if stripped[0] in {'"', "'", "`", ")", "}", ";", "|", "&"}:
            return True
    if entry.first_token in {"-", "*", '"', "'"}:
        return True
    return False


def looks_like_structured_data_fragment(entry: HistoryEntry) -> bool:
    if entry.line_count != 1:
        return False
    stripped = entry.normalized_text.strip()
    if not stripped:
        return False
    if re.fullmatch(r"[\])}]+,?", stripped):
        return True
    if stripped[0] in "[{" and ('":' in stripped or "':" in stripped):
        return True
    return False


def looks_like_progress_output(entry: HistoryEntry) -> bool:
    return (
        entry.line_count == 1 and _PROGRESS_RE.fullmatch(entry.normalized_text.strip()) is not None
    )


def looks_like_indented_text_fragment(entry: HistoryEntry) -> bool:
    if entry.line_count != 1:
        return False
    if not entry.normalized_text[:1].isspace():
        return False
    stripped = entry.normalized_text.strip()
    if not stripped:
        return False
    return not looks_like_commandish_text(stripped)


def looks_like_commandish_text(text: str) -> bool:
    if re.search(r"(?:\$\(|\|\||&&|(?:^|\s)(?:[|;]|<<?|>>?)(?:\s|$))", text):
        return True

    try:
        tokens = shlex.split(text, posix=True)
    except ValueError:
        tokens = text.split()
    if not tokens:
        return False

    command_index = 0
    while command_index < len(tokens) and _ENV_ASSIGNMENT_RE.fullmatch(tokens[command_index]):
        command_index += 1
    while command_index < len(tokens) and tokens[command_index] in _COMMAND_WRAPPERS:
        command_index += 1
    if command_index >= len(tokens):
        return False

    command = tokens[command_index]
    if command.startswith("-"):
        return False
    if command.startswith(("./", "../", "/", "~/")) or "/" in command:
        return True

    tail_tokens = tokens[command_index + 1 :]
    if len(tokens) - command_index <= 2:
        return True
    if any(token.startswith("-") for token in tail_tokens):
        return True
    return any(
        looks_like_pathish_argument(token) or "=" in token or _URL_RE.match(token)
        for token in tail_tokens
    )


def looks_like_pathish_argument(token: str) -> bool:
    if token.startswith(("./", "../", "/", "~/")):
        return True
    return token.count("/") >= 2 or re.search(r"/[^/]+\.[A-Za-z0-9_-]+$", token) is not None


def looks_like_note_style_text(text: str) -> bool:
    return _NOTE_PREFIX_RE.match(text) is not None


def looks_like_message_body_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if stripped in {'"', "'", "`"}:
        return True
    if _BULLET_RE.match(line):
        return True
    if stripped.startswith("-- "):
        return True
    if looks_like_note_style_text(stripped):
        return True
    if line[:1].isspace() and not looks_like_commandish_text(stripped):
        return True
    return stripped[:1].isupper() and not looks_like_commandish_text(stripped)


def is_git_commit_line(line: str) -> bool:
    return re.match(r"^(?:command\s+)?git\s+commit\b", line.strip()) is not None


def is_git_commitish_line(line: str) -> bool:
    stripped = line.strip()
    return is_git_commit_line(stripped) or stripped.startswith("git -m ")


def compress_similarity_groups(entries: list[HistoryEntry], config: DistillConfig) -> None:
    cap_similarity_group(
        entries,
        config,
        key_getter=lambda entry: entry.template_key,
        display_getter=lambda entry: entry.template_display,
    )
    cap_similarity_group(
        entries,
        config,
        key_getter=lambda entry: entry.family_key,
        display_getter=lambda entry: entry.family_display,
    )
    cap_similarity_group(
        entries,
        config,
        key_getter=lambda entry: entry.operation_head_key,
        display_getter=lambda entry: entry.operation_head_display,
        require_placeholder=False,
    )
    cap_similarity_group(
        entries,
        config,
        key_getter=lambda entry: entry.scaffold_key,
        display_getter=lambda entry: entry.scaffold_display,
        require_placeholder=False,
        min_group_size=max(4, config.similarity_group_min_count - 1),
    )


def cap_similarity_group(
    entries: list[HistoryEntry],
    config: DistillConfig,
    key_getter: Callable[[HistoryEntry], str | None],
    display_getter: Callable[[HistoryEntry], str | None],
    *,
    require_placeholder: bool = True,
    min_group_size: int | None = None,
) -> None:
    groups: dict[str, list[HistoryEntry]] = {}
    for entry in entries:
        group_key = key_getter(entry)
        if entry.keep and group_key is not None:
            groups.setdefault(group_key, []).append(entry)

    for group_key, group in groups.items():
        threshold = config.similarity_group_min_count if min_group_size is None else min_group_size
        if len(group) < threshold:
            continue
        if require_placeholder and group_key.count("<") == 0:
            continue
        if len({entry.first_token for entry in group}) < 1:
            continue

        group_display = display_getter(group[0]) or group_key
        for entry in group[: -config.keep_recent_per_template]:
            entry.keep = False
            entry.drop_reason = "similarity_group_capped"
            entry.similarity_group_display = group_display
            entry.diagnostics.append(f"group={group_display}")


def refine_corrections(entries: list[HistoryEntry]) -> None:
    kept = [entry for entry in entries if entry.keep]
    for current, nxt in zip(kept, kept[1:]):
        if current.template_key != nxt.template_key:
            continue
        similarity = SequenceMatcher(a=current.normalized_text, b=nxt.normalized_text).ratio()
        if similarity >= 0.995:
            current.keep = False
            current.drop_reason = "near_duplicate_later_kept"

    last_seen_supersession: dict[str, int] = {}
    for index, entry in enumerate(entries):
        if entry.keep and entry.supersession_key is not None:
            last_seen_supersession[entry.supersession_key] = index

    for index, entry in enumerate(entries):
        if not entry.keep or entry.supersession_key is None:
            continue
        if last_seen_supersession[entry.supersession_key] != index:
            entry.keep = False
            entry.drop_reason = "superseded_variant_later_kept"


def assign_output_timestamps(entries: list[HistoryEntry]) -> None:
    kept = [entry for entry in entries if entry.keep]
    if not kept:
        return

    current_epoch = min((entry.timestamp_epoch or entry.anchor_epoch) for entry in kept)
    for entry in kept:
        desired = entry.timestamp_epoch or entry.anchor_epoch
        current_epoch = max(current_epoch + 1, desired)
        entry.output_epoch = current_epoch


def write_history_file(path: Path, entries: list[HistoryEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fp:
        for entry in entries:
            if entry.output_epoch is None:
                raise ValueError("Output timestamps were not assigned")
            fp.write(f"#{entry.output_epoch}\n")
            fp.write(entry.normalized_text)
            fp.write("\n")


def write_markdown_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# Bash history distillation audit")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    summary = report["summary"]
    lines.append(f"- Source files: {summary['source_files']}")
    lines.append(f"- Parsed entries: {summary['parsed_entries']}")
    lines.append(f"- Kept entries: {summary['kept_entries']}")
    lines.append(f"- Dropped entries: {summary['dropped_entries']}")
    lines.append(f"- Kept templates: {summary['kept_templates']}")
    lines.append("")
    lines.append("## Drop reasons")
    lines.append("")
    for reason, count in sorted(
        report["drop_reasons"].items(), key=lambda item: (-item[1], item[0])
    ):
        lines.append(f"- `{reason}`: {count}")
    lines.append("")
    lines.append("## Dominant kept templates")
    lines.append("")
    for item in report["kept_template_top"]:
        lines.append(f"- `{item['template']}` × {item['count']}")
    lines.append("")
    lines.append("## Similarity groups capped")
    lines.append("")
    if report["capped_templates"]:
        for item in report["capped_templates"]:
            lines.append(f"- `{item['template']}`: kept {item['kept']}, dropped {item['dropped']}")
    else:
        lines.append("- None")
    lines.append("")
    lines.append("## Sample dropped entries")
    lines.append("")
    for item in report["sample_dropped_entries"]:
        lines.append(f"### {item['reason']}")
        lines.append("")
        lines.append(f"- Source: `{item['source']}`")
        lines.append("")
        lines.append("```bash")
        lines.append(item["text"])
        lines.append("```")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_report(
    source_files: list[SourceFile],
    entries: list[HistoryEntry],
    kept: list[HistoryEntry],
    dropped: list[HistoryEntry],
    config: DistillConfig,
) -> dict:
    drop_reasons: dict[str, int] = {}
    for entry in dropped:
        reason = entry.drop_reason or "unknown"
        drop_reasons[reason] = drop_reasons.get(reason, 0) + 1

    kept_template_counts: dict[str, int] = {}
    for entry in kept:
        kept_template_counts[entry.template_display] = (
            kept_template_counts.get(entry.template_display, 0) + 1
        )

    capped_templates: dict[str, dict[str, int]] = {}
    for entry in entries:
        if entry.drop_reason != "similarity_group_capped":
            continue
        template = entry.similarity_group_display or entry.template_display
        info = capped_templates.setdefault(template, {"kept": 0, "dropped": 0})
        info["dropped"] += 1
    for entry in kept:
        for display in {
            entry.template_display,
            entry.family_display,
            entry.operation_head_display,
            entry.scaffold_display,
        }:
            if display is None:
                continue
            if display in capped_templates:
                capped_templates[display]["kept"] += 1

    sample_dropped_entries = []
    seen_reasons: set[str] = set()
    for entry in dropped:
        reason = entry.drop_reason or "unknown"
        if reason in seen_reasons:
            continue
        seen_reasons.add(reason)
        sample_dropped_entries.append(
            {
                "reason": reason,
                "source": entry.source_path,
                "text": entry.normalized_text,
            }
        )
        if len(sample_dropped_entries) >= 10:
            break

    return {
        "config": {
            "keep_recent_per_template": config.keep_recent_per_template,
            "similarity_group_min_count": config.similarity_group_min_count,
            "trivial_short_command_max_len": config.trivial_short_command_max_len,
        },
        "summary": {
            "source_files": len(source_files),
            "parsed_entries": len(entries),
            "kept_entries": len(kept),
            "dropped_entries": len(dropped),
            "kept_templates": len(kept_template_counts),
        },
        "sources": [
            {
                "path": str(source.path),
                "anchor_epoch": source.anchor_epoch,
            }
            for source in source_files
        ],
        "drop_reasons": drop_reasons,
        "kept_template_top": [
            {"template": template, "count": count}
            for template, count in sorted(
                kept_template_counts.items(), key=lambda item: (-item[1], item[0])
            )[:20]
        ],
        "capped_templates": [
            {"template": template, "kept": counts["kept"], "dropped": counts["dropped"]}
            for template, counts in sorted(
                capped_templates.items(), key=lambda item: (-item[1]["dropped"], item[0])
            )
        ],
        "sample_dropped_entries": sample_dropped_entries,
    }
