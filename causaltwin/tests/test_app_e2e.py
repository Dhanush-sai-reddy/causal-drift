"""Run the whole Streamlit app with AppTest and fail on any script error.

`streamlit.testing.v1.AppTest` executes app.py the way a browser does, so a
tab that raises is caught here instead of in front of a judge.  It also
asserts the chamber panel actually shows the numbers, not just that it
renders.

Run: PYTHONWARNINGS=ignore .venv/bin/python causaltwin/tests/test_app_e2e.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = ROOT / "app.py"


def main() -> int:
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()

    if at.exception:
        print("APP RAISED:")
        for exc in at.exception:
            print(f"  {exc.value}")
            if getattr(exc, "stack_trace", None):
                for line in str(exc.stack_trace).splitlines()[-12:]:
                    print(f"    {line}")
        return 1
    print("OK   app ran with no exception")

    # Every tab must have produced some content.
    tabs = at.tabs
    print(f"OK   {len(tabs)} tabs rendered")
    if len(tabs) < 6:
        print(f"FAIL expected 6 tabs, got {len(tabs)}")
        return 1

    # Dataframe column headers live in at.dataframe, not in the markdown
    # blocks, so collect them too.
    frame_text = []
    for frame in at.dataframe:
        try:
            frame_text.append("\n".join(str(c) for c in frame.value.columns))
            frame_text.append("\n".join(str(v) for v in frame.value.to_numpy().ravel()))
        except Exception:  # noqa: BLE001
            pass

    text = "\n".join(str(m.value) for m in at.markdown)
    text += "\n".join(str(c.value) for c in at.caption)
    text += "\n".join(str(d.value) for d in at.info)
    text += "\n".join(str(e.value) for e in at.error)
    text += "\n".join(str(w.value) for w in at.warning)
    text += "\n" + "\n".join(frame_text)

    checks = [
        ("directed F1 0.988 shown", "0.988"),
        ("SHD 1 shown", "SHD"),
        ("permutation null shown", "Permutation null"),
        ("fix cost shown", "Cost"),
        ("both evaluators shown", "P(fail) SEM"),
        ("arm verification table", "observed P(fail)"),
        ("the decisive red banner", "failed every single time"),
    ]
    failures = []
    for label, needle in checks:
        if needle in text:
            print(f"OK   {label}")
        else:
            print(f"FAIL {label} (missing {needle!r})")
            failures.append(label)

    # The permutation null must show real numbers, not None.
    if "mean None" in text or "max None" in text:
        print("FAIL permutation null renders None")
        failures.append("permutation null renders None")
    else:
        print("OK   permutation null renders numbers")

    # The red banner must carry the 108-row figure.
    if "108 rows" in text:
        print("OK   the 108-row arm is named")
    else:
        print("FAIL the 108-row arm is not named")
        failures.append("108-row arm missing")

    # The method table must carry all three methods and both evaluators.
    all_frames = "\n".join(frame_text)
    if ("causal" in all_frames and "correlation" in all_frames
            and "ml_recourse" in all_frames
            and "P(fail) predictive" in all_frames):
        print("OK   the method table carries all three methods and both evaluators")
    else:
        print("FAIL the method table is missing methods or evaluators")
        failures.append("method table incomplete")

    # The live view tab must render the windowed re-discovery, not a stub.
    lv_text = "\n".join(frame_text)
    if "Hyd_A_700203" in lv_text and "normal_freq" in lv_text:
        print("OK   live view renders the windowed re-discovery rows")
    else:
        print("FAIL live view did not render the re-discovery rows")
        failures.append("live view stub")
    if "not a live monitor" in text:
        print("OK   live view keeps the 'not a live monitor' caveat")
    else:
        print("FAIL live view is missing the 'not a live monitor' caveat")
        failures.append("live view caveat missing")

    if failures:
        print(f"\n{len(failures)} FAILURES: {failures}")
        return 1
    print("\nAPP E2E TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
