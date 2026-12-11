import unittest
import numpy as np
from cache_adapter import cached_observation


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.frame=dict(split='val',component_id='G',sample_id='synthetic',roi_bottom=868,
                        association=dict(source_session='s',camera_stamp_ns=1000000000,lidar_stamp_ns=1000000000))
        self.seg=dict(component_id='G',frame_id='enu',origin=[47,133,80],chain_id=1)
        self.a=dict(world_xyzi=np.array([[1,2,3,1]],np.float32),map_ids=np.array([0]),
                    pixel=np.array([[100,867]]),visible=np.array([True]),reason=np.array([0],np.uint8),
                    source_point_index=np.array([12]),point_time_ns=np.array([1000000000]),
                    camera_stamp_ns=np.int64(1000000000),lidar_stamp_ns=np.int64(1000000000),
                    model_probability=np.array([[.94,.02,.02,.02]]),model_semantic=np.array([0],np.uint16))

    def adapt(self):return cached_observation(self.frame,self.seg,'model','sha','cache.npz',self.a)

    def test_valid_roi_and_world_coordinates_preserved(self):
        o=self.adapt();np.testing.assert_array_equal(o.xyz,self.a['world_xyzi'][:,:3])
        self.assertEqual(o.compensation,'already_world_no_further_deskew')
        self.assertEqual(o.point_index[0],12)

    def test_first_batch_roi_exterior_rejected(self):
        self.a['pixel'][0,1]=868
        with self.assertRaises(ValueError):self.adapt()

    def test_full_frame_batch_accepts_lower_image(self):
        self.frame['roi_bottom']=1240;self.a['pixel'][0,1]=1000
        self.assertTrue(self.adapt().valid[0])

    def test_occlusion_rejected(self):
        self.a['visible'][0]=False
        with self.assertRaises(ValueError):self.adapt()

    def test_test_split_rejected_before_prediction_use(self):
        self.frame['split']='test'
        with self.assertRaises(ValueError):self.adapt()

    def test_probability_label_mismatch_rejected(self):
        self.a['model_semantic'][0]=3
        with self.assertRaises(ValueError):self.adapt()

    def test_source_time_mismatch_rejected(self):
        self.a['camera_stamp_ns']=np.int64(2)
        with self.assertRaises(ValueError):self.adapt()


if __name__=='__main__':unittest.main(verbosity=2)
