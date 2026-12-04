#!/usr/bin/env python3
"""ClefTalk button test: prompts you to press each GPIO button and confirms it works.

Run with SYSTEM python (has gpiozero/lgpio):  /usr/bin/python3 test_buttons.py
Wiring assumed: one leg of button -> GPIO pin, other leg -> GND (internal pull-up used).
If your buttons go to 3.3V instead of GND, run with:  --pull-down
"""
import sys
import time

from gpiozero import Button

BUTTONS = [
    (5, "RECORD"),
    (6, "PROCESS"),
    (13, "VOLUME UP"),
    (25, "VOLUME DOWN"),
    (26, "STOP / CANCEL"),
]
WAIT_SECONDS = 15

pull_up = "--pull-down" not in sys.argv
print("=== ClefTalk button test ===")
buttons, busy = {}, {}
for pin, name in BUTTONS:
    try:
        buttons[pin] = Button(pin, pull_up=pull_up, bounce_time=0.05)
    except Exception as exc:  # e.g. pin claimed by a sound-card overlay
        busy[pin] = str(exc)
        print(f"⛔ GPIO {pin} ({name}) unavailable: {exc} — DO NOT press it, skipping")
BUTTONS = [(p, n) for p, n in BUTTONS if p in buttons]
print(f"Wiring mode: button to {'GND (pull-up)' if pull_up else '3.3V (pull-down)'}\n")

# Idle check: a button already reading 'pressed' with nothing touched = wiring problem.
stuck_pins = {p for p, _ in BUTTONS if buttons[p].is_pressed}
if stuck_pins:
    print("WARNING: these read as PRESSED while idle (check wiring / pull mode):")
    for p in sorted(stuck_pins):
        print(f"   - GPIO {p} ({dict(BUTTONS)[p]})")
    print()

results = {}
for pin, name in BUTTONS:
    print(f"👉 Press the {name} button (GPIO {pin}) now... ({WAIT_SECONDS}s)", flush=True)
    # Detect which pin actually fired, so swapped wires are caught too.
    deadline = time.monotonic() + WAIT_SECONDS
    hit = None
    while time.monotonic() < deadline and hit is None:
        for p, b in buttons.items():
            if p not in stuck_pins and b.is_pressed:
                hit = p
                break
        time.sleep(0.01)
    if hit is None:
        print(f"   ❌ No press detected on GPIO {pin}\n")
        results[pin] = "NOT DETECTED"
        continue
    if hit == pin:
        print(f"   ✅ {name} works (GPIO {pin})")
        results[pin] = "OK"
    else:
        other = dict(BUTTONS)[hit]
        print(f"   ⚠️  Got GPIO {hit} ({other}) instead — wires swapped?")
        results[pin] = f"WRONG PIN (got {hit})"
    buttons[hit].wait_for_release(timeout=5)
    time.sleep(0.3)
    print()

print("=== Summary ===")
for pin, name in BUTTONS:
    print(f"  GPIO {pin:>2}  {name:<14} {results[pin]}")
for pin, err in busy.items():
    print(f"  GPIO {pin:>2}  {'(skipped)':<14} BUSY: {err}")
ok = not busy and all(v == "OK" for v in results.values())
print("\nAll buttons OK — ready to wire into ClefTalk." if ok else "\nSome buttons need checking.")
