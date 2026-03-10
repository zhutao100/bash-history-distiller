from __future__ import annotations

import json
import shlex
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import bash_history_distiller.core as core
from bash_history_distiller.core import DistillConfig, distill_history


class DistillerTests(unittest.TestCase):
    def make_config(self, root: Path, inputs: list[str]) -> DistillConfig:
        return DistillConfig(
            inputs=inputs,
            output_history=root / "distilled.bash_history",
            output_report_md=root / "audit.md",
            output_report_json=root / "audit.json",
            keep_recent_per_template=2,
            similarity_group_min_count=4,
        )

    def test_dedupes_trailing_whitespace_and_keeps_latest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text("echo hi  \necho hi\n", encoding="utf-8")

            result = distill_history(self.make_config(root, [str(history)]))

            self.assertEqual([entry.normalized_text for entry in result.entries_kept], ["echo hi"])
            self.assertEqual(result.report["drop_reasons"]["exact_duplicate_later_kept"], 1)

    def test_merges_open_quote_multiline_commit_then_drops_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                textwrap.dedent(
                    """\
                    git commit -m "summary

                    - detail 1
                    - detail 2

                    tail."
                    echo keep
                    """
                ),
                encoding="utf-8",
            )

            result = distill_history(self.make_config(root, [str(history)]))

            kept = [entry.normalized_text for entry in result.entries_kept]
            self.assertEqual(kept, ["echo keep"])
            self.assertIn("multiline_commit_message", result.report["drop_reasons"])

    def test_caps_overrepresented_similarity_templates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                "\n".join(
                    [
                        "tool --resume aaaaaaaaaaaaaaaaaaaaaaaa1",
                        "tool --resume aaaaaaaaaaaaaaaaaaaaaaaa2",
                        "tool --resume aaaaaaaaaaaaaaaaaaaaaaaa3",
                        "tool --resume aaaaaaaaaaaaaaaaaaaaaaaa4",
                        "tool --resume aaaaaaaaaaaaaaaaaaaaaaaa5",
                        "echo unique",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            result = distill_history(self.make_config(root, [str(history)]))
            kept = [entry.normalized_text for entry in result.entries_kept]

            self.assertIn("echo unique", kept)
            self.assertEqual(sum(text.startswith("tool --resume") for text in kept), 2)
            self.assertEqual(result.report["drop_reasons"]["similarity_group_capped"], 3)

    def test_caps_low_value_operation_family_across_distinct_operands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                "\n".join(
                    [
                        "brew info pyenv",
                        "brew info python@3.10",
                        "brew info python@3.11",
                        "brew info shfmt",
                        "echo unique",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            result = distill_history(self.make_config(root, [str(history)]))
            kept = [entry.normalized_text for entry in result.entries_kept]

            self.assertIn("echo unique", kept)
            self.assertEqual(sum(text.startswith("brew info ") for text in kept), 2)
            self.assertEqual(result.report["drop_reasons"]["similarity_group_capped"], 2)

    def test_drops_older_superseded_version_variant_without_family_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                "\n".join(
                    [
                        "pyenv virtualenv --system-site-packages -p /usr/local/opt/python@3.7/bin/python3.7 syspy3.7",
                        "pyenv virtualenv --system-site-packages -p /usr/local/opt/python@3.8/bin/python3.8 syspy3.8",
                        "echo keep",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            config = self.make_config(root, [str(history)])
            config.similarity_group_min_count = 10
            result = distill_history(config)

            self.assertEqual(
                [entry.normalized_text for entry in result.entries_kept],
                [
                    "pyenv virtualenv --system-site-packages -p /usr/local/opt/python@3.8/bin/python3.8 syspy3.8",
                    "echo keep",
                ],
            )
            self.assertEqual(result.report["drop_reasons"]["superseded_variant_later_kept"], 1)

    def test_preserves_constructive_versioned_variants_while_dropping_stale_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                "\n".join(
                    [
                        "pyenv virtualenv --system-site-packages -p /usr/local/opt/python@3.7/bin/python3.7 syspy3.7",
                        "pyenv virtualenv --system-site-packages -p /usr/local/opt/python@3.8/bin/python3.8 syspy3.8",
                        "pyenv virtualenv --symlinks --system-site-packages -p /opt/homebrew/bin/python3.13 venv313",
                        "pyenv virtualenv --symlinks --system-site-packages -v -p /opt/homebrew/bin/python3.13 venv313",
                        "pyenv virtualenv --symlinks --system-site-packages -v mlx-omni-server",
                        "pyenv virtualenv --symlinks --system-site-packages -v playground",
                        "echo keep",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            result = distill_history(self.make_config(root, [str(history)]))
            kept = [entry.normalized_text for entry in result.entries_kept]

            self.assertNotIn(
                "pyenv virtualenv --system-site-packages -p /usr/local/opt/python@3.7/bin/python3.7 syspy3.7",
                kept,
            )
            self.assertIn(
                "pyenv virtualenv --system-site-packages -p /usr/local/opt/python@3.8/bin/python3.8 syspy3.8",
                kept,
            )
            self.assertIn(
                "pyenv virtualenv --symlinks --system-site-packages -p /opt/homebrew/bin/python3.13 venv313",
                kept,
            )
            self.assertIn(
                "pyenv virtualenv --symlinks --system-site-packages -v -p /opt/homebrew/bin/python3.13 venv313",
                kept,
            )
            self.assertEqual(result.report["drop_reasons"]["superseded_variant_later_kept"], 1)

    def test_does_not_family_cap_shell_pipeline_with_low_value_head(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                "\n".join(
                    [
                        "pip list | grep -i env",
                        "pip list | grep -i jupyter",
                        "pip list | grep -i nbstripout",
                        "pip list | grep -i notebook",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            result = distill_history(self.make_config(root, [str(history)]))

            self.assertEqual(
                [entry.normalized_text for entry in result.entries_kept],
                [
                    "pip list | grep -i env",
                    "pip list | grep -i jupyter",
                    "pip list | grep -i nbstripout",
                    "pip list | grep -i notebook",
                ],
            )
            self.assertNotIn("similarity_group_capped", result.report["drop_reasons"])

    def test_caps_generic_nested_low_value_verb_without_tool_specific_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                "\n".join(
                    [
                        "tool namespace remove alpha",
                        "tool namespace remove beta",
                        "tool namespace remove gamma",
                        "tool namespace remove delta",
                        "echo unique",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            result = distill_history(self.make_config(root, [str(history)]))
            kept = [entry.normalized_text for entry in result.entries_kept]

            self.assertIn("echo unique", kept)
            self.assertEqual(sum(text.startswith("tool namespace remove ") for text in kept), 2)
            self.assertEqual(result.report["drop_reasons"]["similarity_group_capped"], 2)

    def test_caps_low_value_operation_head_across_option_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                "\n".join(
                    [
                        "brew info pyenv",
                        "brew info --cask betterzip",
                        "brew info python@3.11",
                        "brew info flux --cask",
                        "echo unique",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            result = distill_history(self.make_config(root, [str(history)]))
            kept = [entry.normalized_text for entry in result.entries_kept]

            self.assertIn("echo unique", kept)
            self.assertEqual(sum(text.startswith("brew info") for text in kept), 2)
            self.assertEqual(result.report["drop_reasons"]["similarity_group_capped"], 2)
            self.assertIn(
                {"template": "brew info", "kept": 2, "dropped": 2},
                result.report["capped_templates"],
            )

    def test_output_is_readable_by_bash_history_builtin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                textwrap.dedent(
                    """\
                    echo alpha
                    printf '%s\\n' one two
                    cat <<'EOF'
                    hello
                    EOF
                    echo omega
                    """
                ),
                encoding="utf-8",
            )

            config = self.make_config(root, [str(history)])
            result = distill_history(config)

            self.assertEqual(
                [entry.normalized_text for entry in result.entries_kept],
                [
                    "echo alpha",
                    "printf '%s\\n' one two",
                    "cat <<'EOF'\nhello\nEOF",
                    "echo omega",
                ],
            )

            quoted = shlex.quote(str(config.output_history))
            proc = subprocess.run(
                [
                    "bash",
                    "-lc",
                    f"HISTFILE=/dev/null; set -o history; history -r {quoted}; history | tail -n +1 >/dev/null",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                self.fail(proc.stderr)

            report = json.loads(config.output_report_json.read_text(encoding="utf-8"))
            self.assertGreaterEqual(report["summary"]["kept_entries"], 2)

    def test_recovers_after_large_incomplete_fragment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                textwrap.dedent(
                    """\
                    git grep "sandbox-exec" $(git for-each-ref --format=
                    echo keep-one
                    echo keep-two
                    echo keep-three
                    """
                ),
                encoding="utf-8",
            )

            with (
                mock.patch.object(core, "_INCOMPLETE_BUFFER_LINE_LIMIT", 3),
                mock.patch.object(core, "_INCOMPLETE_BUFFER_CHAR_LIMIT", 1_000_000),
            ):
                result = distill_history(self.make_config(root, [str(history)]))

            self.assertEqual(
                [entry.normalized_text for entry in result.entries_kept],
                ["echo keep-one", "echo keep-two", "echo keep-three"],
            )
            self.assertEqual(result.report["drop_reasons"]["incomplete_fragment"], 1)

    def test_recovers_after_repeated_fragmentary_continuations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                textwrap.dedent(
                    """\
                          }'
                    echo keep-one
                          }'
                    echo keep-two
                    """
                ),
                encoding="utf-8",
            )

            result = distill_history(self.make_config(root, [str(history)]))

            self.assertEqual(
                [entry.normalized_text for entry in result.entries_kept],
                ["echo keep-one", "echo keep-two"],
            )
            self.assertEqual(result.report["drop_reasons"]["incomplete_fragment"], 1)
            self.assertEqual(result.report["drop_reasons"]["exact_duplicate_later_kept"], 1)

    def test_splits_unmatched_double_quote_before_unrelated_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                textwrap.dedent(
                    """\
                    git reset --soft HEAD~1"
                    echo keep-one
                    echo "keep-two"
                    """
                ),
                encoding="utf-8",
            )

            result = distill_history(self.make_config(root, [str(history)]))

            self.assertEqual(
                [entry.normalized_text for entry in result.entries_kept],
                ["echo keep-one", 'echo "keep-two"'],
            )
            self.assertEqual(result.report["drop_reasons"]["incomplete_fragment"], 1)

    def test_splits_unmatched_backtick_before_unrelated_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                textwrap.dedent(
                    """\
                    qwen-image-mps edit --outdir '/tmp/output`
                    echo keep-one
                    echo `date`
                    """
                ),
                encoding="utf-8",
            )

            result = distill_history(self.make_config(root, [str(history)]))

            self.assertEqual(
                [entry.normalized_text for entry in result.entries_kept],
                ["echo keep-one", "echo `date`"],
            )
            self.assertEqual(result.report["drop_reasons"]["incomplete_fragment"], 1)

    def test_preserves_multiline_prompt_with_non_command_prose_continuation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / ".bash_history"
            history.write_text(
                textwrap.dedent(
                    """\
                    qwen-image-mps edit -p "Transfer the photo into HED image,
                    The output should be a black and white image that displays only the main object outlines.
                    End with continuous thin lines."
                    echo keep
                    """
                ),
                encoding="utf-8",
            )

            result = distill_history(self.make_config(root, [str(history)]))

            self.assertEqual(
                [entry.normalized_text for entry in result.entries_kept],
                [
                    'qwen-image-mps edit -p "Transfer the photo into HED image,\n'
                    "The output should be a black and white image that displays only the main object outlines.\n"
                    'End with continuous thin lines."',
                    "echo keep",
                ],
            )


if __name__ == "__main__":
    unittest.main()
