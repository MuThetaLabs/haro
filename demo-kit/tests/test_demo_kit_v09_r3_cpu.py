#!/usr/bin/env python3
"""CPU-only verification suite for haro-v09-omni-demo-kit-r3 (0 GPU, 0 nvcc, zero binary/weight hashing)."""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import freeze  # noqa: E402

BRAND_LINT = Path(r"D:\experiments\scratch\brand_lint.py")
GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")
FORBIDDEN_PATTERNS = (
    ("v1_0_label", re.compile(r"\bv1\.0\b", re.I)),
    ("vortex_d_branding", re.compile(r"vortex-?d", re.I)),
    ("price_599", re.compile(r"\$\s?599\b")),
    ("realbench", re.compile(r"\brealbench\b", re.I)),
    ("suite_internal", re.compile(r"\bsuite\s+[abcl]\b", re.I)),
    ("internal_run_r15x", re.compile(r"\br15[0-9]\b", re.I)),
    ("internal_run_r76", re.compile(r"\br76\b", re.I)),
    ("internal_wave_w257", re.compile(r"\bw25[0-9]\b", re.I)),
    ("internal_ri491", re.compile(r"\bri-?491\b", re.I)),
)


def _find_bash() -> str:
    if GIT_BASH.is_file():
        return str(GIT_BASH)
    b = shutil.which("bash")
    assert b, "bash not found"
    return b


def _find_ps() -> str:
    ps = shutil.which("powershell.exe") or shutil.which("powershell")
    assert ps, "powershell not found"
    return ps


def _write_fake_bin(bindir: Path, name: str, body: str) -> Path:
    p = bindir / name
    p.write_text(body.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return p


class TestDemoKitV09R3Cpu(unittest.TestCase):
    def test_sh_and_awk_strict_lf_and_bash_syntax(self) -> None:
        bash = _find_bash()
        for name in (
            "start_demo_linux_sm86_250w.sh",
            "start_demo_macos_m4_16gb.sh",
            "guard_linux.sh",
            "power_guard.awk",
            "require_guard.awk",
        ):
            p = HERE / name
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"{name} contains CRLF")
            self.assertNotIn(b"\r", raw, f"{name} contains CR")
            if name.endswith(".sh"):
                syn = subprocess.run([bash, "-n", str(p)], capture_output=True, text=True)
                self.assertEqual(syn.returncode, 0, f"bash -n {name} failed: {syn.stderr}")

        for name in ("start_demo_linux_sm86_250w.sh", "start_demo_macos_m4_16gb.sh"):
            dry = subprocess.run([bash, str(HERE / name), "--dry-run"], capture_output=True, text=True)
            self.assertEqual(dry.returncode, 0, f"dry-run {name} failed: {dry.stderr}")
            for tok in ("Haro v0.9 Omni Demo Kit", "max_tokens=131072", "seed=0", "repeat=1", "DFlash2"):
                self.assertIn(tok, dry.stdout, f"{name} dry-run missing {tok}")

    def test_powershell_syntax_and_dryrun(self) -> None:
        ps = _find_ps()
        for fname in ("PowerGuard.ps1", "start_demo_windows_sm89_80w.ps1"):
            script = str(HERE / fname)
            parse_cmd = (
                "$errs = $null; "
                f"[System.Management.Automation.Language.Parser]::ParseFile('{script}', [ref]$null, [ref]$errs) | Out-Null; "
                "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 1 }"
            )
            res = subprocess.run([ps, "-NoProfile", "-Command", parse_cmd], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"PS syntax error in {fname}: {res.stderr}")

        dry = subprocess.run(
            [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HERE / "start_demo_windows_sm89_80w.ps1"), "-DryRun"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        for tok in ("Haro v0.9 Omni Demo Kit", "--host-kv-coda on", "--haro-splat-vram-reserve-mib 256", "max_tokens=131072", "seed=0", "repeat=1"):
            self.assertIn(tok, dry.stdout)

    def test_power_guard_edge_cases_powershell_and_awk(self) -> None:
        ps = _find_ps()
        bash = _find_bash()
        cases = [
            # (token, expect_win_ok, expect_linux_ok)
            ("80", True, False),
            ("80.00", True, False),
            ("00080.0000", True, False),
            ("250.00", False, True),
            ("250.000000", False, True),
            ("79.9996", False, False),
            ("80.0004", False, False),
            ("80.0005", False, False),
            ("249.9996", False, False),
            ("250.0004", False, False),
            ("250.0005", False, False),
            ("NaN", False, False),
            ("Infinity", False, False),
            ("-Infinity", False, False),
            ("Inf", False, False),
            ("", False, False),
            ("N/A", False, False),
            (" 80.00", False, False),
            ("80.00 ", False, False),
            ("8e1", False, False),
            ("+80.00", False, False),
        ]

        # Test PowerShell Test-HaroWindowsStart directly on all 21 cases in one invocation.
        ps_cases = "; ".join(
            f"@{{v='{tok}'; ok=${str(w_ok).lower()}}}" for tok, w_ok, _ in cases
        )
        ps_script = (
            f". '{HERE / 'PowerGuard.ps1'}'; "
            f"$cases = @({ps_cases}); "
            "foreach ($c in $cases) { "
            "  $got = Test-HaroWindowsStart $c.v '60' 2 $true $true; "
            "  if ($got -ne $c.ok) { Write-Error \"PS mismatch token='$($c.v)' got=$got exp=$($c.ok)\"; exit 1 } "
            "}; "
            "Write-Output 'PS_EDGE_OK=' + $cases.Count"
        )
        r_ps = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script], capture_output=True, text=True)
        self.assertEqual(r_ps.returncode, 0, f"PS edge cases failed:\n{r_ps.stdout}\n{r_ps.stderr}")

        # Test POSIX awk guard_linux.sh on all 21 cases.
        awk_path = (HERE / "power_guard.awk").as_posix()
        req_path = (HERE / "require_guard.awk").as_posix()
        for tok, _, l_ok in cases:
            env = dict(os.environ)
            env["LC_ALL"] = "C"
            env["HARO_LIMIT_IN"] = tok
            env["HARO_TEMP_IN"] = "60"
            r_awk = subprocess.run(
                [bash, "-c", f'awk --posix -f "{awk_path}" -f "{req_path}" </dev/null'],
                env=env,
                capture_output=True,
                text=True,
            )
            got_ok = (r_awk.returncode == 0)
            self.assertEqual(got_ok, l_ok, f"awk mismatch token={tok!r} got={got_ok} exp={l_ok}")

    def test_negative_policy_and_dual_seal_guards(self) -> None:
        bash = _find_bash()
        ps = _find_ps()

        # Policy overrides rejected
        for flag, val in (("--max-tokens", "65536"), ("--seed", "1"), ("--repeat", "2")):
            for sh_name in ("start_demo_linux_sm86_250w.sh", "start_demo_macos_m4_16gb.sh"):
                r = subprocess.run([bash, str(HERE / sh_name), "--dry-run", flag, val], capture_output=True, text=True)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("HARO_ABORT", r.stdout + r.stderr)

        win = str(HERE / "start_demo_windows_sm89_80w.ps1")
        for flag, val in (("-MaxTokens", "65536"), ("-Seed", "1"), ("-Repeat", "2")):
            r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", win, "-DryRun", flag, val], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("HARO_ABORT", r.stdout + r.stderr)

        # Dual seal required: missing freeze_manifest.json must fail both guards.
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "MANIFEST.sha256").write_text("dummy\n", encoding="utf-8")
            shutil.copy(HERE / "power_guard.awk", d / "power_guard.awk")
            shutil.copy(HERE / "require_guard.awk", d / "require_guard.awk")
            shutil.copy(HERE / "guard_linux.sh", d / "guard_linux.sh")
            shutil.copy(HERE / "PowerGuard.ps1", d / "PowerGuard.ps1")
            r_l = subprocess.run(
                [bash, "-c", f'. "{(d / "guard_linux.sh").as_posix()}"; haro_check_linux "{d.as_posix()}" "250.00" "60"'],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_l.returncode, 0, "Linux guard allowed missing freeze_manifest.json")
            r_w = subprocess.run(
                [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", f". '{d / 'PowerGuard.ps1'}'; Assert-HaroStart '{d}' '80.00' '60' 2"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_w.returncode, 0, "Windows guard allowed missing freeze_manifest.json")

        # macOS Swapouts nonzero must fail closed.
        with tempfile.TemporaryDirectory() as td:
            bd = Path(td)
            _write_fake_bin(bd, "vm_stat", "#!/usr/bin/env bash\necho 'Swapouts: 3.'\n")
            env = dict(os.environ)
            env["PATH"] = f"{bd.as_posix()}:{env.get('PATH', '')}"
            r_m = subprocess.run([bash, str(HERE / "start_demo_macos_m4_16gb.sh")], env=env, capture_output=True, text=True)
            self.assertNotEqual(r_m.returncode, 0)
            self.assertIn("Swapouts check failed", r_m.stdout + r_m.stderr)

    def test_manifest_json_and_zero_forbidden_tokens(self) -> None:
        data = json.loads((HERE / "DEMO_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(data["kit_id"], "haro-v09-omni-demo-kit-r3")
        self.assertEqual(data["cross_machine_parity"]["cmake_feature_flags_identical"], "19/19")
        self.assertEqual(data["cross_machine_parity"]["cuda_functions_compiled"], 3957)
        self.assertEqual(data["haro_v09_live_receipts"]["home_vm_rtx3090_250w_sm86"]["64k_tok_s"], 169.08)
        self.assertEqual(data["haro_v09_live_receipts"]["home_vm_rtx3090_250w_sm86"]["200k_tok_s"], 166.52)
        self.assertEqual(data["haro_v09_live_receipts"]["laptop_rtx4090_80w_sm89"]["64k_tok_s"], 97.23)
        self.assertEqual(data["haro_v09_live_receipts"]["laptop_rtx4090_80w_sm89"]["128k_tok_s"], 97.48)
        self.assertEqual(data["haro_v09_live_receipts"]["laptop_rtx4090_80w_sm89"]["256k_tok_s"], 93.09)
        self.assertEqual(data["haro_v09_live_receipts"]["apple_m4_16gb_uma"]["ruler_13task_mean_pct"], 77.08)
        self.assertEqual(data["public_benchmarks"]["mmmu_validation_full_900"]["rtx3090_250w_kv6_ldlq"]["overall_pct"], 81.67)
        self.assertEqual(data["public_benchmarks"]["gpqa_diamond_full_198"]["laptop_rtx4090_80w_kv5_ldlq"]["timeouts_240s"], 40)
        self.assertEqual(data["public_benchmarks"]["gpqa_diamond_full_198"]["laptop_rtx4090_80w_kv5_ldlq"]["connection_errors"], 4)

        for rel in ("start_demo_windows_sm89_80w.ps1", "start_demo_linux_sm86_250w.sh", "start_demo_macos_m4_16gb.sh", "DEMO_MANIFEST.json", "README.md"):
            txt = (HERE / rel).read_text(encoding="utf-8")
            self.assertIn("131072", txt, f"{rel} missing 131072")
            for label, rx in FORBIDDEN_PATTERNS:
                self.assertIsNone(rx.search(txt), f"{rel} matched forbidden token {label}")

    def test_brand_lint_repo_readme_pass(self) -> None:
        res = subprocess.run(
            [sys.executable, "-X", "utf8", str(BRAND_LINT), "--kind", "repo", str(HERE / "README.md")],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(res.returncode, 0, f"brand_lint failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("total_errors=0", res.stdout)

    def test_dual_freeze_verify_ok(self) -> None:
        self.assertEqual(freeze.verify(), 0)


if __name__ == "__main__":
    unittest.main()
