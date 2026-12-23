"""Replay the read-only composition oracle against the compiled startup guard."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

FIELDS = ("peak cap device pin host raw state included_pool tmp private_copy tap "
          "stage shared_saving media decode uma_overlap").split()


def run(lines):
    proc = subprocess.run([str(EXE), "--replay"], text=True, input="\n".join(lines) + "\n",
                          capture_output=True, timeout=60, check=True)
    result = proc.stdout.splitlines()
    if len(result) != len(lines):
        raise RuntimeError("incomplete native reply")
    return result


class Checks(unittest.TestCase):
    def test_replay(self):
        # Capture the exact dictionaries checked by the original generator.
        # Only its output writers are redirected. Its verdict is unchanged.
        cases, expected, controls = [], [], set()
        original = attacks106.check

        def capture(plan):
            verdict = original(plan)
            raw = json.dumps(plan, separators=(",", ":"), allow_nan=False)
            # The upstream check evaluates each successful control again
            # for its diagnostic argument. Keep one copy per distinct plan.
            if verdict == "PASS":
                if raw in controls:
                    return verdict
                controls.add(raw)
            cases.append(raw)
            if verdict == "PASS":
                account = gate106.verify(plan)
                expected.append("OK " + " ".join(str(account[k]) for k in FIELDS))
            else:
                expected.append("REJECT")
            return verdict

        attacks106.check = capture
        try:
            attacks106.run()
        finally:
            attacks106.check = original
        self.assertEqual((len(cases), expected.count("REJECT")), (454, 404))
        for name in ("invalid106.csv", "controls106.csv", "gate_checks106.json"):
            self.assertEqual((OUT/name).read_text("utf-8-sig"), (SPEC/name).read_text("utf-8-sig"))
        for index, (observed, target) in enumerate(zip(run(cases), expected)):
            self.assertEqual(observed, target, f"composition fixture {index}")

    def test_strict_wire(self):
        r = gate106.plan()
        raw = json.dumps(r, separators=(",", ":"))
        bad = [raw + "[]", raw + "\x00", '{"hidden":true,' + raw[1:],
               '{"format":"CHECK106",' + raw[1:],
               raw.replace('"sm":120', '"sm":120.0'),
               raw.replace('"sm":120', '"sm":-1'),
               raw.replace('"epoch":9', '"epoch":8,"epoch":9', 1)]
        for section, key, value in [("owner","reader_leases",False), ("fills","other",2**63-1),
                                    ("media","video_us",2**62), ("envelope","pin_limit",2**64),
                                    ("vision","native",1), ("head","verified",None)]:
            plan = json.loads(raw)
            plan[section][key] = value
            bad.append(json.dumps(plan))
        self.assertEqual(run(bad), ["REJECT"] * len(bad))

    def test_event_edges(self):
        plan = gate106.plan()
        events = plan["schedule"]
        events[1].update(issue=4, ready=5, consume=5, done=6, release=8)
        good = json.dumps(plan)
        events[1]["issue"] -= 1
        ok, fail = run([good, json.dumps(plan)])
        self.assertTrue(ok.startswith("OK "))
        self.assertEqual(fail, "REJECT")

    def test_pipeline_transport(self):
        # Exercise the engine extension without changing the reference wire mask.
        base = json.loads((SPEC / "positive106.json").read_text(encoding="utf8"))
        plan = dict(format="PIPELINE110", depth=32, banks=2, concurrent=1, fenced=True, plan=base)
        base["envelope"]["reserved_peak"] += 1 << 30
        encoded = json.dumps(plan)
        lines = [encoded]
        for key, value in (("depth", 31), ("banks", 1), ("concurrent", 2),
                           ("fenced", False), ("extra", 0)):
            lines.append(json.dumps(dict(plan, **{key: value})))
        for key in ("reserved_peak", "pin_limit", "host_limit"):
            broken = json.loads(encoded)
            broken["plan"]["envelope"][key] = 1
            lines.append(json.dumps(broken))
        exe = OUT / ("test_extension_plans.exe" if os.name == "nt" else "test_extension_plans")
        proc = subprocess.run([str(exe), "--pipeline"], input="\n".join(lines)+"\n",
                              capture_output=True, check=True, text=True, timeout=10)
        replies = proc.stdout.splitlines()
        self.assertEqual(len(replies), len(lines))
        self.assertTrue(replies[0].startswith("OK "))
        baseline = run([json.dumps(base)])[0].split()
        self.assertEqual(baseline[0], "OK")
        n = base["slots"][0]["capacity"]
        u = ((n-576)//64+15)//16
        initial = 66158848+10*(1181952+((1152*u+255)//256)*256)
        self.assertEqual(int(replies[0].split()[1]), int(baseline[1])+initial+(16 << 20))
        self.assertEqual(int(replies[0].split()[2]), int(baseline[4])+(16 << 20)+8190)
        self.assertEqual(replies[1:], ["REJECT"]*(len(lines)-1))
        self.assertEqual(run([encoded]), ["REJECT"])

    def test_native_binding(self):
        path = SPEC / "positive106.json"
        result = subprocess.run([str(EXE), "--bind", str(path)], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "BIND_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    SPEC = args.spec.resolve(strict=True)
    OUT = args.out.resolve(strict=True)
    if OUT.is_relative_to(SPEC) or OUT.is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("use an external build directory")
    EXE = OUT / ("test_startup_guard.exe" if os.name == "nt" else "test_startup_guard")
    sys.path.insert(0, str(SPEC))
    import base106, gate106, attacks106
    if gate106.B != SPEC or base106.B != SPEC:
        raise RuntimeError("wrong oracle")
    base106.B = OUT
    unittest.main(argv=[sys.argv[0]], verbosity=2)
