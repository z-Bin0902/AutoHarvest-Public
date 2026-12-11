import numpy as np
from pkg_harvester_localization.harvest_viewer import Playback, history_at


def test_source_clock_speed_pause_end_and_restart():
    clock = Playback(100., speed=4., now=0.)
    clock.play(now=0.); assert clock.advance(now=2.) == 8.
    clock.set_speed(16., now=3.); assert clock.advance(now=4.) == 28.
    clock.pause(now=5.); assert clock.advance(now=50.) == 44.
    clock.seek(90., now=50.); clock.play(now=50.)
    assert clock.advance(now=51.) == 100. and not clock.playing
    clock.play(now=52.); assert clock.position == 0. and clock.playing


def test_rewind_excludes_future_frames_and_keeps_same_frame_together():
    data = {'observed_s': np.array([.1, .1, 1.2, 4.])}
    assert history_at(data, 0.) == 0
    assert history_at(data, .1) == 2
    assert history_at(data, 4.) == 4
    assert history_at(data, 1.0) == 2
    clock = Playback(4., now=0.); clock.play(now=0.)
    clock.seek(1., now=1.); assert clock.position == 1. and not clock.playing
