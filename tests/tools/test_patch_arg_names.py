"""The patch tool names the arguments it expects when a call gets them wrong.

A model that invents argument names (``path_string`` for ``path``) used to
get back only "path required", which gave it nothing to correct against, so
it re-sent the identical call until the loop guard stepped in.
"""

import json

from tools.file_tools import _handle_patch


def _error(args):
    return json.loads(_handle_patch(args, task_id="patch-arg-names"))["error"]


def test_invented_names_are_named_with_the_right_ones():
    err = _error({
        "mode": "replace",
        "path_string": "/tmp/Cargo.toml",
        "old_string_part": "a",
        "new_string": "b",
    })
    assert "'path_string'" in err and "'old_string_part'" in err
    assert "'path_string' -> 'path'" in err
    assert "'old_string_part' -> 'old_string'" in err
    assert "path, old_string, new_string" in err


def test_missing_field_without_a_stray_name_lists_what_is_required():
    err = _error({"mode": "replace", "old_string": "a", "new_string": "b"})
    assert "missing required field 'path'" in err
    assert "path, old_string, new_string" in err
    assert "unknown" not in err.lower()


def test_unrelated_stray_name_is_reported_without_a_guess():
    err = _error({"mode": "replace", "zzz": 1, "old_string": "a", "new_string": "b"})
    assert "'zzz'" in err
    assert "->" not in err


def test_patch_mode_names_its_own_required_field():
    err = _error({"mode": "patch", "patch_content": "*** Begin Patch"})
    assert "missing required field 'patch'" in err
    assert "'patch_content' -> 'patch'" in err


def test_empty_new_string_is_a_valid_deletion(tmp_path):
    target = tmp_path / "f.txt"
    target.write_text("keep drop\n")
    out = json.loads(_handle_patch(
        {"mode": "replace", "path": str(target), "old_string": " drop", "new_string": ""},
        task_id="patch-arg-names",
    ))
    assert not out.get("error")
    assert target.read_text() == "keep\n"


def test_extra_argument_on_a_complete_call_is_ignored(tmp_path):
    target = tmp_path / "f.txt"
    target.write_text("one\n")
    out = json.loads(_handle_patch(
        {"mode": "replace", "path": str(target), "old_string": "one",
         "new_string": "two", "note": "harmless"},
        task_id="patch-arg-names",
    ))
    assert not out.get("error")
    assert target.read_text() == "two\n"


def test_short_stray_name_gets_no_rename_guess():
    err = _error({"mode": "replace", "a": "/tmp/x", "old_string": "a", "new_string": "b"})
    assert "missing required field 'path'" in err
    assert "Unknown argument: 'a'" in err
    assert "->" not in err


def test_empty_old_string_and_empty_patch_are_missing():
    assert "'old_string'" in _error(
        {"mode": "replace", "path": "/tmp/x", "old_string": "", "new_string": "b"})
    assert "missing required field 'patch'" in _error({"mode": "patch", "patch": ""})


def test_non_string_mode_keeps_the_unknown_mode_error():
    out = json.loads(_handle_patch({"mode": ["replace"], "path": "x"}, task_id="patch-arg-names"))
    assert "Unknown mode" in out["error"]
