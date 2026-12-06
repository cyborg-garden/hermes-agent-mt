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
    ({"repo": "https://x/y", "sha": SHA, "requires_hermes": ">=0.22.5,<0.23.6"}, ""),
    ({"repo": "https://x/y", "sha": SHA, "requires_hermes": ">=0.1\n::error::x"},
     "requires_hermes must be comparator clauses"),
    ({"repo": "https://x/y", "sha": SHA, "requires_hermes": 0.23}, "requires_hermes must be a string"),
    (["not", "a", "mapping"], "entry yaml must be a mapping"),
    (None, "entry yaml is empty or unparseable"),
])
def test_entry_fields_are_refused_before_use(entry, bad):
    verdict = fields.source_fields(entry)["BAD"]
    assert verdict.startswith(bad) if bad else verdict == ""


# ── fork: on an upstream-sync pull request, entries unchanged from upstream are inherited ──

_ENTRY = "plugin-catalog/inherited.yaml"


@pytest.fixture
def synced(tmp_path, monkeypatch):
    """A checkout holding one catalog entry, with the commit that stands for the synced upstream release.
    ``validated`` records each entry the gate actually ran; ``fail`` makes those entries fail."""
    import subprocess
    from types import SimpleNamespace

    def git(*args):
        return subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args],
                              cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    (tmp_path / "plugin-catalog").mkdir()
    (tmp_path / _ENTRY).write_text("repo: https://fixture.invalid/p\nsha: " + "a" * 40 + "\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "upstream release")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHANGED_FILES", _ENTRY)
    monkeypatch.setenv("IS_UPSTREAM_SYNC", "true")
    monkeypatch.setenv("SYNC_UPSTREAM_COMMIT", git("rev-parse", "HEAD"))
    state = SimpleNamespace(root=tmp_path, validated=[], fail=False)

    def validate_entry(entry, workroot, *, core_version=None, fail_on_default_rebuild=False):
        state.validated.append(entry)
        if state.fail:
            raise gate.EntryRejected("hermes plugins validate failed")
    monkeypatch.setattr(gate, "validate_entry", validate_entry)
    return state


def test_sync_pr_does_not_revalidate_an_entry_unchanged_from_upstream_and_lists_it(synced, capsys):
    synced.fail = True  # it would fail if it ran
    assert gate.main([]) == 0
    out = capsys.readouterr().out
    assert synced.validated == []
    assert "not re-validated: 1 entry" in out and f"  - {_ENTRY}" in out
    assert "INHERITED: 1 entry" in out and "::error" not in out


def test_sync_pr_validates_an_entry_the_fork_edited(synced, capsys):
    (synced.root / _ENTRY).write_text((synced.root / _ENTRY).read_text(encoding="utf-8") + "\n", encoding="utf-8")
    synced.fail = True
    assert gate.main([]) == 1
    out = capsys.readouterr().out
    assert synced.validated == [_ENTRY]
    assert f"::error file={_ENTRY}::" in out and "INHERITED" not in out


def test_sync_pr_validates_an_entry_the_fork_added_beside_inherited_ones(synced, monkeypatch, capsys):
    added = "plugin-catalog/ours.yaml"
    (synced.root / added).write_text("repo: https://fixture.invalid/ours\n", encoding="utf-8")
    monkeypatch.setenv("CHANGED_FILES", f"{_ENTRY}\n{added}")
    assert gate.main([]) == 0
    out = capsys.readouterr().out
    assert synced.validated == [added]
    assert f"✅ PASS: {added}" in out and "INHERITED: 1 entry" in out
    synced.validated.clear()
    synced.fail = True
    assert gate.main([]) == 1 and synced.validated == [added]


def test_a_symlinked_entry_is_never_inherited(synced):
    target = synced.root / "plugin-catalog" / "real.yaml"
    (synced.root / _ENTRY).rename(target)
    (synced.root / _ENTRY).symlink_to(target)
    assert gate.main([]) == 0  # the stub passes it; what matters is that the gate ran on it
    assert synced.validated == [_ENTRY]


@pytest.mark.parametrize("env", [
    {"IS_UPSTREAM_SYNC": "false"},
    {"IS_UPSTREAM_SYNC": ""},
    {"SYNC_UPSTREAM_COMMIT": ""},
    {"SYNC_UPSTREAM_COMMIT": "main"},
])
def test_every_entry_is_validated_outside_a_sync_pr_with_a_named_upstream_commit(synced, monkeypatch, capsys, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    synced.fail = True
    assert gate.main([]) == 1
    assert synced.validated == [_ENTRY]
    assert "INHERITED" not in capsys.readouterr().out
