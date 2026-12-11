import unittest
from unittest.mock import patch
from playback_timing import playback_rate, target_ns, wait_until

class PlaybackTests(unittest.TestCase):
    def test_invalid_rates(self):
        for value in [0,-1,float('nan'),float('inf'),0.24,4.01]:
            with self.subTest(value=value),self.assertRaises(ValueError):
                playback_rate(value)

    def test_source_clock_and_cross_sensor_spacing(self):
        # Realistic GNSS/IMU epoch; scaling must never change source stamps.
        source=[1791436358916296504+i for i in [0,2000000,100000000,200000000]]
        unchanged=source[:];origin=29000000000000
        for rate in [0.25,0.5,1,2,4]:
            deadlines=[target_ns(origin,s,source[0],playback_rate(rate)) for s in source]
            self.assertEqual(deadlines,sorted(deadlines))
            self.assertEqual(deadlines[0],origin)
            self.assertEqual(deadlines[-1]-origin,round(200000000/rate))
        self.assertEqual(source,unchanged)
        self.assertEqual(target_ns(origin,source[0]+1,source[0],1),origin+1)

    def test_long_source_gap_wait_is_interruptible(self):
        with patch('playback_timing.time.monotonic_ns',side_effect=[0,1000000000,2100000000]),patch('playback_timing.time.sleep') as sleep:
            wait_until(2000000000)
        self.assertEqual([c.args[0] for c in sleep.call_args_list],[1.0,1.0])

    def test_late_publication_does_not_reset_source_schedule(self):
        # Consumer delay cannot slide future deadlines or rewrite source time.
        self.assertEqual(target_ns(1000000000,5000000000,3000000000,2),2000000000)
        with patch('playback_timing.time.monotonic_ns',return_value=3000000000),patch('playback_timing.time.sleep') as sleep:
            wait_until(2000000000)
        sleep.assert_not_called()

if __name__=='__main__':unittest.main()
