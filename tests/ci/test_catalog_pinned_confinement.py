"""The pinned-source gate's confinement and field rules, on any POSIX host.

``test_plugin_catalog_ci_confinement.py`` runs the whole workflow step and is Linux-only; these
cases pin the two decisions it rests on: a resolved path must stay inside the pinned clone, and
PR-controlled entry fields are refused before anything uses them.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "ci"))

import catalog_entry_fields as fields
import catalog_validate_pinned_entries as gate

pytestmark = pytest.mark.platforms("posix")


@pytest.fixture
def clone(tmp_path):
    root = tmp_path / "clone"
    (root / "plugin").mkdir(parents=True)
    (root / ".git").mkdir()
    (tmp_path / "outside").mkdir()
    return root


def test_symlink_escaping_the_clone_is_found_behind_an_in_clone_link(clone, tmp_path):
    # plugin/ext -> ../lib is confined; the walk must still reach lib/evil -> outside.
    (clone / "lib").mkdir()
    (clone / "lib" / "evil").symlink_to(tmp_path / "outside")
    (clone / "plugin" / "ext").symlink_to("../lib")
    root = os.path.realpath(clone)
    assert gate.escaping_symlink(root) == f"{root}/lib/evil"
    assert gate.is_confined(f"{root}/plugin/ext", root)
    assert not gate.is_confined(f"{root}/plugin/ext/evil", root)


def test_in_clone_links_and_git_internals_pass(clone, tmp_path):
    (clone / "plugin" / "alias.yaml").symlink_to("plugin.yaml")
    (clone / ".git" / "hook").symlink_to(tmp_path / "outside")
    root = os.path.realpath(clone)
    assert gate.escaping_symlink(root) is None
    assert gate.is_confined(root, root)
    # A sibling sharing the clone's name as a prefix is outside it.
    assert not gate.is_confined(root + "-other", root)


SHA = "a" * 40


@pytest.mark.parametrize("entry, bad", [
    ({"repo": "https://x/y", "sha": SHA, "subdir": "plugin"}, ""),
    ({"repo": "https://x/y", "sha": SHA, "subdir": None}, ""),
    ({"repo": "https://x/y", "sha": SHA, "subdir": "../x"}, "subdir must be a relative path"),
    ({"repo": "https://x/y", "sha": SHA, "subdir": 0}, "subdir must be a string"),
    ({"repo": "file:///x", "sha": SHA}, "repo must be an https:// git URL"),
    ({"repo": "https://x/y\n::error::x", "sha": SHA}, "repo must be an https:// git URL"),
    ({"repo": "https://x/y", "sha": SHA + "\n"}, "sha must be exactly 40 lowercase hex"),
    ({"repo": "https://x/y", "sha": "main"}, "sha must be exactly 40 lowercase hex"),
    ({"repo": "https://x/y", "sha": SHA, "attested_binaries": ["bin/host"]}, ""),
    ({"repo": "https://x/y", "sha": SHA, "attested_binaries": ["../../etc/passwd"]},
     "attested_binaries entry '../../etc/passwd' is not a plain relative path"),
    ({"repo": "https://x/y", "sha": SHA, "attested_binaries": ["/bin/sh"]},
     "attested_binaries entry '/bin/sh' is not a plain relative path"),
    (["not", "a", "mapping"], "entry yaml must be a mapping"),
    (None, "entry yaml is empty or unparseable"),
])
def test_entry_fields_are_refused_before_use(entry, bad):
    verdict = fields.source_fields(entry)["BAD"]
    assert verdict.startswith(bad) if bad else verdict == ""


# ── fork: upstream-sync tolerance for entries upstream published and whose source has moved ──

_ENTRY = "plugin-catalog/gone.yaml"


@pytest.fixture
def synced(tmp_path, monkeypatch):
    """A checkout holding one catalog entry, with the commit that stands for the synced upstream release."""
    import subprocess

    def git(*args):
        return subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args],
                              cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    (tmp_path / "plugin-catalog").mkdir()
    (tmp_path / _ENTRY).write_text("repo: https://fixture.invalid/gone\nsha: " + "a" * 40 + "\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "upstream release")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHANGED_FILES", _ENTRY)
    monkeypatch.setenv("IS_UPSTREAM_SYNC", "true")
    monkeypatch.setenv("SYNC_UPSTREAM_COMMIT", git("rev-parse", "HEAD"))
    return tmp_path


def _fail_with(monkeypatch, error):
    def validate_entry(entry, workroot):
        raise error
    monkeypatch.setattr(gate, "validate_entry", validate_entry)


def test_sync_pr_tolerates_an_unresolvable_entry_unchanged_from_upstream_and_lists_it(synced, monkeypatch, capsys):
    _fail_with(monkeypatch, gate.PinUnresolved("clone failed for https://fixture.invalid/gone"))
    assert gate.main([]) == 0
    out = capsys.readouterr().out
    assert f"::warning file={_ENTRY}::tolerated" in out and "clone failed" in out
    assert "TOLERATED: 1 entry" in out and f"  - {_ENTRY}" in out
    assert "::error" not in out


def test_an_entry_the_fork_edited_is_not_tolerated(synced, monkeypatch, capsys):
    (synced / _ENTRY).write_text((synced / _ENTRY).read_text(encoding="utf-8") + "\n", encoding="utf-8")
    _fail_with(monkeypatch, gate.PinUnresolved("clone failed for https://fixture.invalid/gone"))
    assert gate.main([]) == 1
    assert f"::error file={_ENTRY}::clone failed" in capsys.readouterr().out


def test_an_entry_the_fork_added_is_not_tolerated(synced, monkeypatch, capsys):
    added = "plugin-catalog/ours.yaml"
    (synced / added).write_text("repo: https://fixture.invalid/ours\n", encoding="utf-8")
    monkeypatch.setenv("CHANGED_FILES", added)
    _fail_with(monkeypatch, gate.PinUnresolved("pinned sha is not a commit object"))
    assert gate.main([]) == 1
    assert f"::error file={added}::" in capsys.readouterr().out


def test_only_an_unresolvable_source_is_tolerated(synced, monkeypatch, capsys):
    # The entry resolves but its plugin fails a gate: upstream's bytes do not excuse that.
    _fail_with(monkeypatch, gate.EntryRejected("hermes plugins validate failed"))
    assert gate.main([]) == 1
    assert "TOLERATED" not in capsys.readouterr().out


@pytest.mark.parametrize("env", [
    {"IS_UPSTREAM_SYNC": "false"},
    {"SYNC_UPSTREAM_COMMIT": ""},
    {"SYNC_UPSTREAM_COMMIT": "main"},
])
def test_nothing_is_tolerated_outside_a_sync_pr_with_a_named_upstream_commit(synced, monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    _fail_with(monkeypatch, gate.PinUnresolved("clone failed for https://fixture.invalid/gone"))
    assert gate.main([]) == 1


def test_a_missing_repo_and_a_missing_pin_are_the_unresolvable_refusals(tmp_path, monkeypatch):
    import subprocess

    # The gate bounds each git call with coreutils ``timeout``, which macOS lacks: run git directly.
    monkeypatch.setattr(gate, "_run", lambda argv, timeout=None, **kwargs: subprocess.run(
        argv, stdin=subprocess.DEVNULL, check=False, **kwargs))
    with pytest.raises(gate.PinUnresolved, match="clone failed"):
        gate._checkout_pin(str(tmp_path / "no-such-repo"), "a" * 40, str(tmp_path / "c1"))
    origin = tmp_path / "origin"
    origin.mkdir()
    for args in (["init", "-q"], ["-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "x",
                                  "--allow-empty"]):
        subprocess.run(["git", *args], cwd=origin, check=True, capture_output=True)
    with pytest.raises(gate.PinUnresolved, match="not a commit object"):
        gate._checkout_pin(str(origin), "b" * 40, str(tmp_path / "c2"))
