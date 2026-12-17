"""Run the loaded RL skill on a Mini Pupper 4 through a command profile, and save its log.

Runs on the computer that talks to the robot, with the `mpx` SDK installed (it reuses ``mpx_tool``'s RobotClient).
The robot's address comes from ``--ip`` or the environment variable ``MPX_HOST``; it is never written to a file.

    python robot_run.py --profile 1:0 3:0.3 2:0 --expect gallop_sku1_fdb --out logs/run01   # stand, 0.3 m/s 3 s, zero
    python robot_run.py --profile 3:0.3 --dry --out logs/dry01        # no servo moves
    python robot_run.py --test                                        # the board's self-test and network timing
    python robot_run.py --bits 32                                     # how the board runs the network (32, 16, 8)
    python robot_run.py --profile 3:0.4 --telemetry 50 --out logs/run02# also record the measured joints at 50 Hz

The firmware's sequence: 1 s gyro bias (hands off), 2 s ramp to the stand, ``--hold`` s holding it, then the policy
runs (its clock starts here). The profile's clock starts when the robot first reports the run phase; before that the
command is zero. After the profile the command stays zero until the run's time (profile + ``--tail``) is up; then the
firmware ramps to the stand for 1 s, holds 2 s and goes limp. Ctrl+C commands zero for 1.5 s, then stops (the same
ramp); a second Ctrl+C stops at once.

The command is resent every 0.25 s (the firmware's dead-man stops a run within 2 s without it). A fall goes limp:
the automatic get-up is off unless ``--getup-auto``.
"""
import argparse
import base64
import csv
import json
import os
import socket
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path

from mpx_tool.sdk.robot import RobotClient, RobotError

KEEPALIVE_S = 0.25
ZERO_BEFORE_STOP_S = 1.5


def parse_profile(items):
    out = []
    for it in items:
        s, v = it.split(":")
        out.append((float(s), float(v)))
    return out


def command_at(profile, t):
    acc = 0.0
    for s, v in profile:
        acc += s
        if t < acc:
            return v
    return 0.0


class Telemetry(threading.Thread):
    """The robot's read-only telemetry WebSocket (/v1/telemetry/stream), one CSV row per frame."""

    def __init__(self, host, port, rate_hz, path):
        super().__init__(daemon=True)
        self.host, self.port, self.rate_hz, self.path = host, port, rate_hz, path
        self.stop_flag = threading.Event()
        self.frames = 0
        self.error = ""

    def _send_text(self, sock, text):
        data = text.encode()
        mask = os.urandom(4)
        head = bytes([0x81, 0x80 | len(data)]) if len(data) < 126 else bytes([0x81, 0xFE]) + struct.pack(">H", len(data))
        sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def _recv_exact(self, sock, n):
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("closed")
            buf += chunk
        return buf

    def _recv_frame(self, sock):
        b0, b1 = self._recv_exact(sock, 2)
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", self._recv_exact(sock, 2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self._recv_exact(sock, 8))[0]
        mask = self._recv_exact(sock, 4) if b1 & 0x80 else None
        data = self._recv_exact(sock, n)
        if mask:
            data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        return b0 & 0x0F, data

    def run(self):
        try:
            sock = socket.create_connection((self.host, self.port), timeout=5)
            key = base64.b64encode(os.urandom(16)).decode()
            sock.sendall((f"GET /v1/telemetry/stream HTTP/1.1\r\nHost: {self.host}\r\nUpgrade: websocket\r\n"
                          f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
            resp = b""
            while b"\r\n\r\n" not in resp:
                resp += sock.recv(1024)
            if b" 101 " not in resp.split(b"\r\n", 1)[0]:
                raise ConnectionError(resp.split(b"\r\n", 1)[0].decode(errors="replace"))
            self._send_text(sock, json.dumps({"rate_hz": self.rate_hz}))
            sock.settimeout(1.0)
            with open(self.path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["pc_t", "t_ms", "gx", "gy", "gz", "ax", "ay", "az", "roll", "pitch", "yaw", "volts"]
                           + [f"j{i}" for i in range(1, 13)])
                while not self.stop_flag.is_set():
                    try:
                        op, data = self._recv_frame(sock)
                    except socket.timeout:
                        continue
                    if op == 8:
                        break
                    if op != 1:
                        continue
                    d = json.loads(data)
                    if "joints_deg" not in d:
                        continue
                    imu = d.get("imu") or {}
                    att = d.get("attitude") or {}
                    bat = d.get("battery") or {}
                    joints = d.get("joints_deg") or [None] * 12
                    w.writerow([f"{time.monotonic():.4f}", d.get("t_ms")] + [imu.get(k) for k in ("gx", "gy", "gz", "ax", "ay", "az")]
                               + [att.get(k) for k in ("roll", "pitch", "yaw")] + [bat.get("volts")] + joints)
                    self.frames += 1
            sock.close()
        except Exception as e:  # reported, never stops the run
            self.error = str(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default=os.environ.get("MPX_HOST"))
    ap.add_argument("--port", type=int, default=80)
    ap.add_argument("--profile", nargs="+", help="SECONDS:VX segments of the run phase, e.g. 1:0 3:0.3 2:0")
    ap.add_argument("--tail", type=float, default=0.5, help="s of zero command after the profile, before time up")
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--getup-auto", action="store_true", help="let the firmware run its get-up after a fall")
    ap.add_argument("--telemetry", type=int, default=0, metavar="HZ")
    ap.add_argument("--expect", metavar="NAME",
                    help="select the uploaded policy ('custom') and refuse to run unless its name is NAME")
    ap.add_argument("--bits", type=int, choices=(32, 16, 8))
    ap.add_argument("--test", action="store_true", help="the board's self-test (no motion)")
    ap.add_argument("--yes", action="store_true", help="skip the 3 s countdown")
    ap.add_argument("--out", help="folder for the log, the status and the command timeline")
    a = ap.parse_args()
    if not a.ip:
        sys.exit("give --ip or set MPX_HOST")
    c = RobotClient(host=a.ip, port=a.port)

    if a.bits:
        print(json.dumps(c.policy_action("weights", bits=a.bits, timeout=120)))
    if a.test:
        print(json.dumps(c.policy_action("test", timeout=120)))
    if not a.profile:
        return

    profile = parse_profile(a.profile)
    total = sum(s for s, _ in profile) + a.tail
    out = Path(a.out or time.strftime("run_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    st = c.policy_status()
    if a.expect and not (st.get("builtin") == "custom" and st.get("loaded") and st.get("name") == a.expect):
        # after a reboot the robot may come up with its built-in walk selected; selecting reloads the file from flash,
        # so only when needed (a reload can fail on fragmented memory: loaded false)
        c.policy_action("policy", name="custom", timeout=120)
        st = c.policy_status()
    if st.get("active"):
        sys.exit("a run is already on")
    if a.expect and (st.get("builtin") != "custom" or st.get("name") != a.expect):
        sys.exit(f"the loaded policy is {st.get('builtin')}/{st.get('name')!r}, not custom/{a.expect!r}: not running")
    before = {k: st.get(k) for k in ("name", "weight_bits", "weights_worst_deg", "temp_max_c", "last_stop")}
    try:   # a unit whose battery reading is broken may not answer this route
        before["battery"] = c._request("GET", "/v1/robot/battery", timeout=5)
    except (RobotError, OSError) as e:
        before["battery"] = {"error": f"{type(e).__name__}: {e}"}
    print(f"{st.get('name')} at {st.get('weight_bits')} bits; profile {a.profile}, run {total:g} s"
          f"{' DRY' if a.dry else ''}; get-up {'on' if a.getup_auto else 'off'}")
    if not a.yes and sys.stdin.isatty():
        print("Hands off, robot still (the gyro is measured at the start). Ctrl+C stops.")
        for n in (3, 2, 1):
            print(f"  {n}", flush=True)
            time.sleep(1)

    tel = None
    if a.telemetry:
        tel = Telemetry(a.ip, a.port, a.telemetry, out / "telemetry.csv")
        tel.start()
    timeline = []
    t0 = time.monotonic()
    t0_record = {"t0_monotonic": t0}
    r = c.policy_action("run", timeout=60, seconds=total, hold=a.hold, dry=a.dry, log=True,
                        getup_auto=bool(a.getup_auto), vx=0.0, vy=0.0, wz=0.0)
    run_t0 = None
    seen_active = bool(r.get("active"))
    last_phase = None
    # The keepalive "cmd" goes out every KEEPALIVE_S from a pool of threads, not waiting for the last reply: on a slow
    # link (replies of 0.3-1 s) a sequential loop starves the firmware's 2 s dead-man. The newest reply drives the loop.
    pool = ThreadPoolExecutor(max_workers=8)
    pending = []
    newest = [0.0, r]

    def send(vx, sent):
        try:
            reply = c.policy_action("cmd", timeout=3.0, vx=vx, vy=0.0, wz=0.0)
        except (RobotError, OSError) as e:      # OSError: a socket timeout on a slow link
            return sent, vx, e
        return sent, vx, reply
    try:
        while time.monotonic() - t0 < total + a.hold + 20.0:
            now = time.monotonic()
            phase = r.get("phase") or r.get("state")
            if run_t0 is None and phase == "run":
                run_t0 = now
            vx = command_at(profile, now - run_t0) if run_t0 is not None else 0.0
            if phase != last_phase:
                print(f"  {now - t0:5.1f} s  {phase}")
                last_phase = phase
            time.sleep(KEEPALIVE_S)
            pending.append(pool.submit(send, vx, time.monotonic()))
            done = [f for f in pending if f.done()]
            pending = [f for f in pending if not f.done()]
            for f in done:
                sent, vx_sent, reply = f.result()
                if isinstance(reply, Exception):
                    print(f"  {type(reply).__name__}: {reply} (the robot stops by itself within 2 s without a command)")
                    continue
                timeline.append((round(time.monotonic() - t0, 3), reply.get("phase"), vx_sent,
                                 reply.get("cmd", [None])[0], reply.get("tilt_deg"), reply.get("temp_max_c"),
                                 reply.get("late_steps")))
                if sent >= newest[0]:
                    newest[:] = [sent, reply]
            r = newest[1]
            seen_active = seen_active or bool(r.get("active"))
            if seen_active and not r.get("active"):
                break
    except KeyboardInterrupt:
        # A stop from running speed ramps the legs straight to the stand, which a galloping policy may not survive:
        # command zero first so the policy stops itself, then stop. A second Ctrl+C stops at once.
        try:
            print(f"\nzero command for {ZERO_BEFORE_STOP_S:g} s, then stop (Ctrl+C again: stop now)")
            t_zero = time.monotonic()
            while time.monotonic() - t_zero < ZERO_BEFORE_STOP_S:
                pending.append(pool.submit(send, 0.0, time.monotonic()))
                time.sleep(KEEPALIVE_S)
        except KeyboardInterrupt:
            pass
        print("stopping")
        try:
            c.policy_action("stop")
        except (RobotError, OSError):
            pass
        time.sleep(4.0)
    pool.shutdown(wait=True, cancel_futures=True)
    if tel:
        tel.stop_flag.set()
        tel.join(timeout=3)
    def retry(fn, tries=6):          # a slow link: each request may time out; try again
        for k in range(tries):
            try:
                return fn()
            except (RobotError, OSError):
                if k == tries - 1:
                    raise
                time.sleep(0.5)
    st = {}
    for _ in range(40):
        st = retry(c.policy_status)
        if not st.get("active") and not st.get("log_saving"):
            break
        time.sleep(0.5)
    if st.get("active"):
        retry(lambda: c.policy_action("stop"))
    (out / "status_after.json").write_text(json.dumps(st, indent=1))
    (out / "status_before.json").write_text(json.dumps(before, indent=1))
    (out / "args.json").write_text(json.dumps({**{k: v for k, v in vars(a).items() if k != "ip"}, **t0_record}, indent=1))
    with open(out / "timeline.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pc_s", "phase", "vx_sent", "vx_robot", "tilt_deg", "temp_max_c", "late_steps"])
        w.writerows(timeline)
    log = retry(c.policy_log)
    (out / "rl_run.csv").write_text(log)
    print(f"done: {st.get('last_stop')}; {st.get('steps')} steps, {st.get('late_steps')} late; "
          f"log {max(0, len(log.splitlines()) - 1)} rows -> {out}")
    if tel:
        print(f"telemetry: {tel.frames} frames{' (' + tel.error + ')' if tel.error else ''}")


if __name__ == "__main__":
    main()
