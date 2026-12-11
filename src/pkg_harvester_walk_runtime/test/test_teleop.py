"""Keyboard teleop logic: hold-to-drive deadman, bounded curvature, stop before reversing."""
import pytest
from pkg_harvester_walk_runtime.teleop import TeleopLogic


def run(logic, keys, t0, t1, dt=.05):
    out, t = [], t0
    while t < t1:
        for k in keys.get(round(t, 2), []):
            logic.key(k, t)
        out.append(logic.step(t, dt))
        t = round(t + dt, 2)
    return out


def test_hold_to_drive_ramps_and_deadman_stops():
    lg = TeleopLogic(1.68, 3.)
    held = {round(.05 * i, 2): ['w'] for i in range(0, 40, 2)}          # key repeat every 0.1 s for 2 s
    out = run(lg, held, 0., 2.)
    assert out[-1][0] == pytest.approx(.5, abs=1e-6)                    # reached the forward limit
    assert all(b[0] - a[0] <= .35 * .05 + 1e-9 for a, b in zip(out, out[1:]))
    tail = run(lg, {}, 2., 4.)
    assert tail[-1][0] == 0.                                            # released: deadman stops the tracks


def test_turn_never_below_minimum_radius_and_no_pivot():
    lg = TeleopLogic(1.68, 3., turn_radius=1.)                           # requested radius is clamped to 3 m
    keys = {round(.05 * i, 2): ['w', 'a'] for i in range(0, 60, 2)}
    out = run(lg, keys, 0., 3.)
    v, w, left, right = out[-1]
    assert w > 0 and abs(w) <= abs(v) / 3. + 1e-9 and right > left
    lg2 = TeleopLogic(1.68, 3.)
    assert run(lg2, {0.: ['a']}, 0., .5)[-1] == (0., 0., 0., 0.)        # steering alone never turns on the spot


def test_reverse_request_stops_first_and_space_stops_now():
    lg = TeleopLogic(1.68, 3.)
    run(lg, {round(.05 * i, 2): ['w'] for i in range(0, 40, 2)}, 0., 2.)
    out = run(lg, {round(2. + .05 * i, 2): ['s'] for i in range(0, 40, 2)}, 2., 4.)
    speeds = [o[0] for o in out]
    first_negative = next(i for i, v in enumerate(speeds) if v < 0)
    assert 0. in speeds[:first_negative + 1]                            # passed through standstill
    lg.key(' ', 4.)
    assert run(lg, {}, 4., 5.)[-1][0] == 0.
    assert not run(lg, {}, 5., 5.2, )[-1][0]


def test_fixed_keyboard_ignores_speed_keys_and_does_not_coast_after_stop_or_deadman():
    logic = TeleopLogic(1.68,3.,v_forward=.2,v_reverse=.15)
    logic.fixed_field_request = True
    logic.key('-',0.);logic.key('+',0.)
    logic.key('w',0.)
    assert logic.step(.05,.05)[0] == .2
    logic.key(' ',.06)
    assert logic.step(.1,.05)[0] == 0.
    logic.key('s',.2)
    assert logic.step(.25,.05)[0] == -.15
    assert logic.step(1.,.05)[0] == 0.
