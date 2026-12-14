"""Regression tests for scratch-path rm exemptions and structural dd/rm detection."""

from tools.approval import detect_dangerous_command


class TestScratchRmAndAnchoredDdPatterns:
    """Sensor false-positive regression tests for rm scratch cleanup and dd."""

    def test_single_file_rm_in_tmp_not_flagged(self):
        cmd = "rm -f /tmp/bsky_resp.json"
        dangerous, _, _ = detect_dangerous_command(cmd)
        assert dangerous is False

    def test_multi_file_rm_in_tmp_and_opt_data_not_flagged(self):
        cmd = "rm -f /tmp/bsky_resp.json /var/tmp/check.log /opt/data/work/probe.py"
        dangerous, _, _ = detect_dangerous_command(cmd)
        assert dangerous is False

    def test_rm_quoted_spaces_in_scratch_path_not_flagged(self):
        cmd = 'rm -f "/tmp/my scratch file.txt" "/opt/data/work/sub dir/out.json"'
        dangerous, _, _ = detect_dangerous_command(cmd)
        assert dangerous is False

    def test_rm_with_parent_traversal_out_of_tmp_still_flagged(self):
        cmd = "rm -f /tmp/../etc/passwd"
        dangerous, _, desc = detect_dangerous_command(cmd)
        assert dangerous is True
        assert desc == "delete in root path"

    def test_rm_recursive_in_tmp_still_flagged(self):
        cmd = "rm -rf /tmp/build_dir"
        dangerous, _, desc = detect_dangerous_command(cmd)
        assert dangerous is True
        assert desc == "recursive delete"

    def test_rm_in_system_path_still_flagged(self):
        cmd = "rm -f /etc/hosts"
        dangerous, _, desc = detect_dangerous_command(cmd)
        assert dangerous is True
        assert desc == "delete in root path"

    def test_rm_mixed_tmp_and_system_path_still_flagged(self):
        cmd = "rm -f /tmp/ok.txt /etc/hosts"
        dangerous, _, desc = detect_dangerous_command(cmd)
        assert dangerous is True
        assert desc == "delete in root path"

    def test_rm_prose_inside_git_commit_not_flagged(self):
        cmd = 'git commit -m "document rm /tmp/x behavior and rm /etc/hosts check"'
        dangerous, _, _ = detect_dangerous_command(cmd)
        assert dangerous is False

    def test_dd_prose_across_lines_not_flagged(self):
        cmd = 'echo "dd summary"\ngit log --grep="if=1"'
        dangerous, _, _ = detect_dangerous_command(cmd)
        assert dangerous is False

    def test_dd_word_in_echo_with_if_equals_not_flagged(self):
        cmd = 'echo "dd notes: check if=ready before proceeding"'
        dangerous, _, _ = detect_dangerous_command(cmd)
        assert dangerous is False

    def test_real_dd_disk_copy_still_flagged(self):
        for cmd in (
            "dd if=/dev/zero of=/tmp/test.img bs=1M count=1",
            "sudo dd bs=4M if=/tmp/in.iso of=/dev/sdb",
            "true && dd if=/dev/urandom of=/tmp/key bs=32 count=1",
            "/bin/dd if=/dev/zero of=/tmp/out bs=1M count=1",
            "command dd if=/dev/zero of=/tmp/out bs=1M count=1",
            "nice -n 10 dd if=/dev/zero of=/tmp/out bs=1M count=1",
        ):
            dangerous, _, desc = detect_dangerous_command(cmd)
            assert dangerous is True, cmd
            assert desc == "disk copy"

    def test_rm_bypass_attempts_with_trailing_flags_or_paths_still_flagged(self):
        for cmd, expected_desc in (
            ("/bin/rm -rf /tmp/foo", "recursive delete"),
            ("/usr/bin/rm -f /etc/passwd", "delete in root path"),
            ("command rm -rf /tmp/foo", "recursive delete"),
            ("nice rm -rf /tmp/foo", "recursive delete"),
            ("rm -f /tmp/ok.txt -- /etc/passwd", "delete in root path"),
            ("rm -f /tmp/ok.txt -f /etc/passwd", "delete in root path"),
            ("rm /tmp/ok.txt -r /tmp/dir", "recursive delete"),
            ("rm /tmp/ok.txt --recursive /tmp/dir", "recursive delete (long flag)"),
            ("rm -f /tmp/ok.txt rel.txt /etc/passwd", "delete in root path"),
            ('rm -f "/tmp/foo bar" /etc/passwd', "delete in root path"),
            ("rm -f /tmp/", "delete in root path"),
            ("rm -f /opt/data", "delete in root path"),
            ("rm -d /tmp/some_dir", "delete in root path"),
            ("rm --dir /tmp/some_dir", "delete in root path"),
            ('echo "$(rm -rf /tmp/foo)"', "recursive delete"),
            ('echo "`rm -f /etc/hosts`"', "delete in root path"),
        ):
            dangerous, _, desc = detect_dangerous_command(cmd)
            assert dangerous is True, cmd
            assert desc == expected_desc, (cmd, desc)
