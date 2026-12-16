"""
Wait until the mixing chamber has stayed below a threshold for a hold time, then exit 0.

Reads the MXC through the Bluefors Control Software API (bluefors.BlueforsClient.from_config(), read-only)
once per --interval seconds. A valid reading below --threshold-mk starts (or continues) the hold; a reading
above it, or an invalid one (the RuOx reads INVALID when warm), resets the hold. A failed connection is logged
and neither starts nor resets the hold.

Exit codes: 0 = held below threshold for --hold-min minutes; 2 = --deadline passed first.

    python -u scripts/wait_for_mxc.py --threshold-mk 50 --hold-min 30 --deadline 11:00
"""
import argparse
import sys
import time
from datetime import datetime, timedelta

sys.path.insert(0, r"C:\Users\metlab\Documents\code\DR\fridge")
from bluefors import BlueforsClient  # noqa: E402


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold-mk", type=float, default=50.0)
    ap.add_argument("--hold-min", type=float, default=30.0)
    ap.add_argument("--interval", type=float, default=60.0, help="seconds between readings")
    ap.add_argument("--deadline", default="11:00", help="HH:MM local time, today or the next occurrence")
    args = ap.parse_args()

    now = datetime.now()
    hh, mm = (int(v) for v in args.deadline.split(":"))
    deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if deadline <= now:
        deadline += timedelta(days=1)
    log(f"waiting for MXC < {args.threshold_mk} mK held {args.hold_min} min; deadline {deadline:%Y-%m-%d %H:%M}")

    client = None
    below_since = None
    last_report = 0.0
    while True:
        now = datetime.now()
        if now >= deadline:
            log(f"deadline reached; MXC {'below since ' + format(below_since, '%H:%M') if below_since else 'not below'}"
                f" {args.threshold_mk} mK")
            sys.exit(2)
        try:
            if client is None:
                client = BlueforsClient.from_config()
            try:
                mxc_mk = client.get_mxc_temperature() * 1000
            except Exception as e:  # INVALID reading (warm RuOx) and similar value errors
                if "INVALID" in str(e) or "No valid reading" in str(e):
                    mxc_mk = None
                else:
                    raise
            if mxc_mk is not None and mxc_mk < args.threshold_mk:
                if below_since is None:
                    below_since = now
                    log(f"MXC {mxc_mk:.2f} mK: below {args.threshold_mk} mK, hold started")
                held = (now - below_since).total_seconds() / 60
                if held >= args.hold_min:
                    log(f"MXC {mxc_mk:.2f} mK: below {args.threshold_mk} mK since {below_since:%H:%M} "
                        f"({held:.1f} min); done")
                    sys.exit(0)
            else:
                if below_since is not None:
                    log(f"MXC {'INVALID' if mxc_mk is None else f'{mxc_mk:.2f} mK'}: above threshold again, hold reset")
                below_since = None
            if time.time() - last_report > 600:  # a status line every 10 min
                temps = client.get_all_temperatures()
                log(f"MXC {'INVALID' if mxc_mk is None else f'{mxc_mk:.2f} mK'}, "
                    + ", ".join(f"{k} {v:.3g} K" for k, v in temps.items())
                    + (f"; held {(now - below_since).total_seconds() / 60:.1f} min" if below_since else ""))
                last_report = time.time()
        except Exception as e:
            log(f"read failed ({type(e).__name__}: {e}); retrying")
            client = None
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
