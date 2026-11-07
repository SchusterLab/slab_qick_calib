"""
Yokogawa GS200 DC source over Ethernet, for flux biasing in current or voltage mode.

The GS200 takes SCPI commands on TCP port 7655. Only what a flux bias needs is wrapped
here. Currents are in mA and voltages in V in this API (A and V on the wire). The Yoko
closes a connection that sits idle, so every command reconnects once if the socket has
dropped; a ``dcflux`` left over from an earlier cell keeps working.

Example (current mode):
    from slab_qick_calib.helpers.yoko import connect_yoko, ramp_current_mA, YokoBias

    dcflux = connect_yoko(address="10.108.30.37")
    dcflux.set_output(True)
    ramp_current_mA(dcflux, 0.5, ramp_speed_mA_per_s=0.01)
    meas.ResSpecFlux(cfg_dict, qi=2, bias_source=YokoBias(dcflux), params={
        "dc_start": -1, "dc_stop": 1, "expts_dc": 41})      # mA
    meas.QubitSpecFlux(cfg_dict, qi=2, bias_source=YokoBias(dcflux), params={
        "dc_start": -1, "dc_stop": 1, "expts_dc": 41, "recenter_res": True})   # mA; fit results in mA

Example (voltage mode):
    from slab_qick_calib.helpers.yoko import connect_yoko, switch_mode, ramp_voltage_V, YokoVoltageBias

    dcflux = connect_yoko(address="10.108.30.37", mode=None)         # keep the present mode for now
    switch_mode(dcflux, "voltage", current_limit_mA=5, range_V=10)   # zeroes and turns off first if on in current mode
    dcflux.set_output(True)
    meas.ResSpecFlux(cfg_dict, qi=2, bias_source=YokoVoltageBias(dcflux), params={
        "dc_start": -2, "dc_stop": 2, "expts_dc": 41})      # V
"""

import socket
import time

_FUNC = {"current": "CURR", "voltage": "VOLT"}


class YokoGS200:
    """Minimal SCPI-over-socket driver for a Yokogawa GS200."""

    def __init__(self, address, port=7655, timeout=5.0):
        self.address = address
        self.port = port
        self.timeout = timeout
        self._sock = None
        self._buf = b""
        self._reconnects = 0
        self._connect()

    def _connect(self):
        self._sock = socket.create_connection((self.address, self.port), timeout=self.timeout)
        self._buf = b""

    def reconnect(self):
        """Drop the socket and open a new one. The Yoko closes connections that sit idle."""
        self.close()
        self._connect()
        self._reconnects += 1

    def _send(self, cmd):
        if self._sock is None:
            raise ConnectionError("not connected")
        self._sock.sendall((cmd + "\n").encode())

    def _readline(self):
        while b"\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError(f"Yokogawa at {self.address} closed the connection")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line.decode().strip()

    def write(self, cmd):
        """Send a command; reconnects and resends once if the connection has dropped."""
        try:
            self._send(cmd)
        except OSError:
            self.reconnect()
            self._send(cmd)

    def query(self, cmd):
        """Send a query and return the reply; reconnects and retries once if the connection has dropped."""
        try:
            self._send(cmd)
            return self._readline()
        except OSError:
            self.reconnect()
            self._send(cmd)
            return self._readline()

    def close(self):
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def idn(self):
        return self.query("*IDN?")

    def get_error(self):
        """Oldest entry in the instrument's error queue, e.g. '0,"No error"'."""
        return self.query(":SYST:ERR?")

    # ---- output and mode ----

    def set_output(self, state=True):
        """Turn the output on or off. The output jumps to the present setpoint when turned on."""
        if state and not self.get_output():
            if self.get_mode() == "CURR":
                level, unit = self.get_current_mA(), "mA"
            else:
                level, unit = self.get_voltage_V(), "V"
            if level != 0:
                print(f"Warning: Yoko output turning on at {level:+.6f} {unit} (a step from 0)")
        self.write(f":OUTP {'ON' if state else 'OFF'}")

    def get_output(self):
        return bool(int(float(self.query(":OUTP?"))))

    def get_mode(self):
        """'CURR' or 'VOLT'."""
        return self.query(":SOUR:FUNC?").upper()[:4]

    def set_mode(self, mode):
        """Switch to 'current' or 'voltage' sourcing. The output must be off."""
        func = _FUNC[mode]
        if self.get_mode() == func:
            return
        if self.get_output():
            raise RuntimeError(f"Turn the Yoko output off before switching to {mode} mode")
        self.write(f":SOUR:FUNC {func}")

    # ---- level and range, in instrument units (A or V) for the active mode ----

    def _get_level(self):
        return float(self.query(":SOUR:LEV?"))

    def _get_range(self):
        return float(self.query(":SOUR:RANG?"))

    def _set_level(self, value, tol, scale=1.0, unit=""):
        """Set the level, read it back, and raise if the Yoko did not take it.

        value and tol are in instrument units; scale and unit only format the error message.
        """
        for attempt in range(2):
            n_reconnects = self._reconnects
            self.write(f":SOUR:LEV {value:.6E}")
            readback = self._get_level()
            if abs(readback - value) <= tol:
                return readback
            if attempt == 0 and self._reconnects != n_reconnects:
                continue    # the write went to a dead socket and was lost; send it again on the new one
            raise RuntimeError(
                f"Yoko did not accept {value * scale:+.6f} {unit} (reads {readback * scale:+.6f} {unit}): "
                f"{self.get_error()}"
            )

    # ---- current mode (mA) ----

    def get_range_mA(self):
        return self._get_range() * 1e3

    def set_range_mA(self, range_mA):
        """Set the current range (1, 10, 100 or 200 mA)."""
        self.write(f":SOUR:RANG {range_mA * 1e-3:.6E}")

    def get_current_mA(self):
        """Current setpoint in mA (current mode)."""
        return self._get_level() * 1e3

    def set_current_mA(self, current_mA, tol_mA=None):
        """Set the current immediately and check it was accepted (current mode)."""
        if tol_mA is None:
            tol_mA = 1e-4 * self.get_range_mA()
        return self._set_level(current_mA * 1e-3, tol_mA * 1e-3, 1e3, "mA") * 1e3

    def get_voltage_limit_V(self):
        """Voltage limiter (compliance) used in current mode, in V."""
        return float(self.query(":SOUR:PROT:VOLT?"))

    def set_voltage_limit_V(self, limit_V):
        """
        Set the voltage limiter used in current mode (1 to 30 V), and check it was accepted.

        With the limiter below (current x line resistance) the Yoko clamps the current while
        the setpoint readback still shows the requested value.
        """
        self.write(f":SOUR:PROT:VOLT {limit_V:.6E}")
        readback = self.get_voltage_limit_V()
        if abs(readback - limit_V) > 1e-3 * max(abs(limit_V), 1e-3):
            raise RuntimeError(
                f"Yoko did not accept a {limit_V} V voltage limit (reads {readback} V): {self.get_error()}"
            )
        return readback

    # ---- voltage mode (V) ----

    def get_range_V(self):
        return self._get_range()

    def set_range_V(self, range_V):
        """Set the voltage range (0.01, 0.1, 1, 10 or 30 V)."""
        self.write(f":SOUR:RANG {range_V:.6E}")

    def get_voltage_V(self):
        """Voltage setpoint in V (voltage mode)."""
        return self._get_level()

    def set_voltage_V(self, voltage_V, tol_V=None):
        """Set the voltage immediately and check it was accepted (voltage mode)."""
        if tol_V is None:
            tol_V = 1e-4 * self.get_range_V()
        return self._set_level(voltage_V, tol_V, 1.0, "V")

    def get_current_limit_mA(self):
        """Current limiter used in voltage mode, in mA."""
        return float(self.query(":SOUR:PROT:CURR?")) * 1e3

    def set_current_limit_mA(self, limit_mA):
        """Set the current limiter used in voltage mode, and check it was accepted."""
        self.write(f":SOUR:PROT:CURR {limit_mA * 1e-3:.6E}")
        readback = self.get_current_limit_mA()
        if abs(readback - limit_mA) > 1e-3 * max(abs(limit_mA), 1e-3):
            raise RuntimeError(
                f"Yoko did not accept a {limit_mA} mA current limit (reads {readback} mA): {self.get_error()}"
            )
        return readback


def connect_yoko(address, port=7655, timeout=5.0, mode="current", current_limit_mA=None, verbose=True):
    """
    Connect to a GS200 and put it in current or voltage mode.

    The mode is only switched when the output is off (use ``switch_mode`` to change it
    while the output is on); the output state and level are otherwise left as they are.

    Args:
        address: IP address of the Yoko
        mode: 'current' (default), 'voltage', or None to keep whatever mode the Yoko is in
        current_limit_mA: Voltage mode only: current limiter to set, in mA. If None,
            the instrument's present limit is kept (and printed).

    Returns:
        YokoGS200
    """
    if mode is not None and mode not in _FUNC:
        raise ValueError("mode must be 'current', 'voltage' or None")
    if current_limit_mA is not None and mode != "voltage":
        raise ValueError("current_limit_mA only applies in voltage mode")

    yoko = YokoGS200(address, port=port, timeout=timeout)
    try:
        if mode is not None:
            yoko.set_mode(mode)
        if current_limit_mA is not None:
            yoko.set_current_limit_mA(current_limit_mA)
    except Exception:
        yoko.close()
        raise

    if verbose:
        state = "on" if yoko.get_output() else "off"
        if yoko.get_mode() == "CURR":
            print(f"Connected to {yoko.idn()} at {address}: current mode, range {yoko.get_range_mA():g} mA, "
                  f"voltage limit {yoko.get_voltage_limit_V():g} V, output {state}, {yoko.get_current_mA():+.6f} mA")
        else:
            print(f"Connected to {yoko.idn()} at {address}: voltage mode, range {yoko.get_range_V():g} V, "
                  f"current limit {yoko.get_current_limit_mA():g} mA, output {state}, {yoko.get_voltage_V():+.6f} V")
    return yoko


def _ramp(yoko, func, target, speed, step_time_s, scale, unit, verbose):
    """
    Ramp the active level to ``target`` (in ``unit``) at ``speed`` units/s.

    The level follows the clock, start + speed * elapsed, so the requested speed holds
    however long each instrument command takes. A new level is set about every
    step_time_s, and each one is checked.
    """
    if speed <= 0 or step_time_s <= 0:
        raise ValueError("ramp speed and step_time_s must be positive")
    if yoko.get_mode() != func:
        raise RuntimeError(f"Yoko is not in {'current' if func == 'CURR' else 'voltage'} mode")
    if not yoko.get_output():
        raise RuntimeError("Yoko output is off; call set_output(True) first")

    tol = 1e-4 * yoko._get_range()
    start = yoko._get_level() * scale
    duration = abs(target - start) / speed

    t0 = time.time()
    n_steps = 0
    while True:
        frac = 1.0 if duration <= 0 else min(1.0, (time.time() - t0) / duration)
        final = yoko._set_level((start + (target - start) * frac) / scale, tol, scale, unit) * scale
        n_steps += 1
        if frac >= 1.0:
            break
        time.sleep(min(step_time_s, max(0.0, t0 + duration - time.time())))

    if verbose:
        print(f"Yoko: ramped {start:+.6f} {unit} -> {final:+.6f} {unit} in {n_steps} steps "
              f"({time.time() - t0:.1f} s)")
    return final


def ramp_current_mA(yoko, target_mA, ramp_speed_mA_per_s=0.01, step_time_s=0.1, verbose=True):
    """
    Ramp the Yoko current from its present setpoint to ``target_mA`` at a fixed speed.

    The output must be on and in current mode. Each step is checked, so a value the
    Yoko rejects (e.g. outside the range) stops the ramp with the instrument's error.

    Args:
        yoko: YokoGS200
        target_mA: Final current in mA
        ramp_speed_mA_per_s: Ramp speed in mA/s (default: 0.01)
        step_time_s: Time between steps in s (default: 0.1)
        verbose: Print the start and end values (default: True)

    Returns:
        float: Final current read back from the Yoko, in mA
    """
    return _ramp(yoko, "CURR", target_mA, ramp_speed_mA_per_s, step_time_s, 1e3, "mA", verbose)


def ramp_voltage_V(yoko, target_V, ramp_speed_V_per_s=0.01, step_time_s=0.1, verbose=True):
    """
    Ramp the Yoko voltage from its present setpoint to ``target_V`` at a fixed speed.

    The output must be on and in voltage mode. Each step is checked, so a value the
    Yoko rejects (e.g. outside the range) stops the ramp with the instrument's error.

    Args:
        yoko: YokoGS200
        target_V: Final voltage in V
        ramp_speed_V_per_s: Ramp speed in V/s (default: 0.01)
        step_time_s: Time between steps in s (default: 0.1)
        verbose: Print the start and end values (default: True)

    Returns:
        float: Final voltage read back from the Yoko, in V
    """
    return _ramp(yoko, "VOLT", target_V, ramp_speed_V_per_s, step_time_s, 1.0, "V", verbose)


def switch_mode(yoko, mode, ramp_speed=0.01, step_time_s=0.1, current_limit_mA=None, range_V=None,
                range_mA=None, voltage_limit_V=None, verbose=True):
    """
    Put the Yoko in 'current' or 'voltage' mode, whatever state it is in now.

    If the output is on in the other mode, the level is first ramped to zero (at
    ``ramp_speed`` in the present mode's unit, mA/s or V/s) and the output turned off,
    because the GS200 only switches mode with the output off. The output is left off;
    call ``yoko.set_output(True)`` when ready. If the Yoko is already in ``mode``,
    nothing is ramped and only the limiter / range are applied.

    Args:
        yoko: YokoGS200
        mode: 'current' or 'voltage'
        ramp_speed: Speed of the ramp to zero in the present mode (mA/s or V/s)
        step_time_s: Time between ramp steps in s
        current_limit_mA: Voltage mode only: current limiter to set, in mA
        range_V: Voltage mode only: range to set (0.01, 0.1, 1, 10 or 30 V)
        range_mA: Current mode only: range to set (1, 10, 100 or 200 mA)
        voltage_limit_V: Current mode only: voltage limiter (compliance) to set, 1 to 30 V.
            It must exceed (current x line resistance) or the current is silently clamped.
        verbose: Print the ramp and the final state

    Returns:
        YokoGS200 (the same object)
    """
    if mode not in _FUNC:
        raise ValueError("mode must be 'current' or 'voltage'")
    if current_limit_mA is not None and mode != "voltage":
        raise ValueError("current_limit_mA only applies in voltage mode")
    if range_V is not None and mode != "voltage":
        raise ValueError("range_V only applies in voltage mode")
    if range_mA is not None and mode != "current":
        raise ValueError("range_mA only applies in current mode")
    if voltage_limit_V is not None and mode != "current":
        raise ValueError("voltage_limit_V only applies in current mode")

    present = yoko.get_mode()
    if present != _FUNC[mode]:
        if yoko.get_output():
            if present == "CURR":
                ramp_current_mA(yoko, 0.0, ramp_speed, step_time_s, verbose=verbose)
            else:
                ramp_voltage_V(yoko, 0.0, ramp_speed, step_time_s, verbose=verbose)
            yoko.set_output(False)
        yoko.set_mode(mode)

    if mode == "voltage":
        if range_V is not None:
            yoko.set_range_V(range_V)
        if current_limit_mA is not None:
            yoko.set_current_limit_mA(current_limit_mA)
    else:
        if range_mA is not None:
            yoko.set_range_mA(range_mA)
        if voltage_limit_V is not None:
            yoko.set_voltage_limit_V(voltage_limit_V)

    if verbose:
        state = "on" if yoko.get_output() else "off"
        if mode == "current":
            print(f"Yoko: current mode, range {yoko.get_range_mA():g} mA, voltage limit "
                  f"{yoko.get_voltage_limit_V():g} V, output {state}, {yoko.get_current_mA():+.6f} mA")
        else:
            print(f"Yoko: voltage mode, range {yoko.get_range_V():g} V, current limit "
                  f"{yoko.get_current_limit_mA():g} mA, output {state}, {yoko.get_voltage_V():+.6f} V")
    return yoko


class YokoBias:
    """
    Bias source for the flux sweeps (ResSpecFlux, QubitSpecFlux): a GS200 in current mode, values in mA.

    Every move, including between sweep points, is a ramp at ramp_speed_mA_per_s.
    """

    unit = "mA"
    label = "Yoko Current (mA)"

    def __init__(self, yoko, ramp_speed_mA_per_s=0.01, step_time_s=0.1):
        self.yoko = yoko
        self.ramp_speed_mA_per_s = ramp_speed_mA_per_s
        self.step_time_s = step_time_s
        self.name = f"yoko {yoko.address} current"

    def get(self):
        return self.yoko.get_current_mA()

    def set(self, value):
        """Move to a sweep point (ramped, without printing)."""
        return ramp_current_mA(self.yoko, value, self.ramp_speed_mA_per_s, self.step_time_s, verbose=False)

    def ramp(self, value):
        """Move to a new value before a sweep (ramped, with a printout)."""
        return ramp_current_mA(self.yoko, value, self.ramp_speed_mA_per_s, self.step_time_s, verbose=True)


class YokoVoltageBias:
    """
    Bias source for the flux sweeps (ResSpecFlux, QubitSpecFlux): a GS200 in voltage mode, values in V.

    Every move, including between sweep points, is a ramp at ramp_speed_V_per_s.
    """

    unit = "V"
    label = "Yoko Voltage (V)"

    def __init__(self, yoko, ramp_speed_V_per_s=0.01, step_time_s=0.1):
        self.yoko = yoko
        self.ramp_speed_V_per_s = ramp_speed_V_per_s
        self.step_time_s = step_time_s
        self.name = f"yoko {yoko.address} voltage"

    def get(self):
        return self.yoko.get_voltage_V()

    def set(self, value):
        """Move to a sweep point (ramped, without printing)."""
        return ramp_voltage_V(self.yoko, value, self.ramp_speed_V_per_s, self.step_time_s, verbose=False)

    def ramp(self, value):
        """Move to a new value before a sweep (ramped, with a printout)."""
        return ramp_voltage_V(self.yoko, value, self.ramp_speed_V_per_s, self.step_time_s, verbose=True)
