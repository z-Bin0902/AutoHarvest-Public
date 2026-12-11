from bindings import *
import unittest,numpy as np
from scipy.signal import sosfilt,sosfilt_zi
from scipy.spatial.transform import Rotation
from heading_filter import HeadingESKF as Reference
from navigation_acceleration import HeadingESKF,filter_one
class Native(unittest.TestCase):
    def test_prediction_and_updates(self):
        cfg=read(ROOT/'config/run.json')['navigation']['fusion'];rng=np.random.default_rng(71)
        args=(rng.normal(size=3),rng.normal(size=3),Rotation.from_rotvec([.2,-.3,.4]).as_matrix(),cfg)
        a=Reference(*args);b=HeadingESKF(*args)
        for i in range(2000):
            acc=rng.normal(size=3)+[0,0,9.81];gyro=rng.normal(size=3)*.1;dt=.002
            a.predict(acc,gyro,dt);b.predict(acc,gyro,dt)
            if i%100==0:
                z=a.observation(gyro)[0]+rng.normal(size=6)*.01;a.update(z,gyro,True);b.update(z,gyro,True)
        for name in ['p','v','r','P','ba','bg']:np.testing.assert_allclose(getattr(a,name),getattr(b,name),atol=2e-11)
        self.assertRaises(ValueError,b.predict,acc,gyro,.01)
    def test_single_sample_filter(self):
        sos=np.array(read(ROOT/'config/run.json')['navigation']['fusion']['imu_filter']['sos']);rng=np.random.default_rng(14)
        data=rng.normal(size=(5000,6));za=sosfilt_zi(sos)[:,:,None]*data[0];zb=za.copy()
        reference,_=sosfilt(sos,data,axis=0,zi=za);actual=[]
        for x in data:y,zb=filter_one(sos,x,zb);actual.append(y)
        np.testing.assert_allclose(reference,actual,atol=2e-14)
if __name__=='__main__':unittest.main(verbosity=2)
