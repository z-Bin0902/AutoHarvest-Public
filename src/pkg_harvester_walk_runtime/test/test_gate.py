from pkg_harvester_walk_runtime.core import DriveGate


def running():
    gate = DriveGate()
    gate.start(0.)
    assert gate.step(.1,0,0,0,0,True,True,False,False,True)[2] is None
    assert gate.step(.8,0,0,0,0,True,True,False,False,True)[2] == 'enable'
    gate.response(True,.81)
    assert gate.step(.9,0,0,0,0,True,True,True,True,True)[:2] == (0,0)
    assert gate.state == 'RUNNING'
    return gate


def test_planned_reverse_requires_real_stop_and_new_handshake():
    g = running()
    assert g.step(1,.5,.5,.5,0,True,True,True,True,True)[:2] == (.5,.5)
    assert g.step(1.1,-.5,-.5,.4,0,True,True,True,True,True) == (0,0,'disable')
    assert g.step(1.8,-.5,-.5,.1,0,True,True,False,False,True)[2] is None
    g.step(2.,-.5,-.5,0,0,True,True,False,False,True)
    assert g.step(2.7,-.5,-.5,0,0,True,True,False,False,True) == (0,0,'enable')
    g.response(True,2.71)
    g.step(2.8,-.5,-.5,0,0,True,True,True,True,True)
    assert g.step(2.9,-.5,-.5,0,0,True,True,True,True,True)[:2] == (-.5,-.5)


def test_feedback_loss_latches_until_operator_start():
    g = running()
    assert g.step(1,.5,.5,0,0,True,False,True,True,True) == (0,0,'disable')
    assert g.state == 'FAULT'
    assert g.step(2,.5,.5,0,0,True,True,True,True,True) == (0,0,None)
    g.start(3.)
    assert g.state == 'STOPPING'


def test_sensor_loss_and_permission_loss_stop():
    for ready,armed,automatic in [(True,False,True),(True,True,False)]:
        g = running()
        assert g.step(1,.5,.5,.2,0,ready,True,armed,automatic,True) == (0,0,'disable')
        assert g.state == 'FAULT'


def test_stationary_angular_motion_delays_enable():
    g = DriveGate()
    g.start(0.)
    for t in [.1,.8,1.5]:
        assert g.step(t,0,0,0,.1,True,True,False,False,True)[2] is None
    assert g.state == 'STOPPING'


def test_rejected_enable_and_timeout_do_not_retry():
    g = DriveGate()
    g.start(0.)
    g.step(.1,0,0,0,0,True,True,False,False,True)
    g.step(.8,0,0,0,0,True,True,False,False,True)
    g.response(False,.9,'not stopped')
    assert g.state == 'FAULT'
    assert g.step(1,0,0,0,0,True,True,False,False,True)[2] is None
    g.start(2.)
    assert g.step(13,0,0,0,0,False,False,False,False,True)[2] == 'disable'

def test_short_input_loss_holds_zero_then_recovers_without_enable():
    g=running()
    assert g.step(1,.5,.5,.2,0,False,True,True,True,True)==(0,0,None)
    assert g.state=='HOLD'
    assert g.step(1.2,.5,.5,.1,0,True,True,True,True,True)==(0,0,None)
    g.step(1.4,.5,.5,0,0,True,True,True,True,True)
    assert g.step(2.5,.5,.5,0,0,True,True,True,True,True)==(0,0,None)
    assert g.state=='RUNNING'
    assert g.step(2.6,.5,.5,0,0,True,True,True,True,True)==(.5,.5,None)

def test_hold_timeout_c8_loss_and_operator_stop_cannot_auto_resume():
    for cause in ('timeout','feedback','permission','operator'):
        g=running();g.step(1,.5,.5,0,0,False,True,True,True,True)
        if cause=='operator':g.halt('operator_stop')
        else:g.step(12 if cause=='timeout' else 2,.5,.5,0,0,False,cause!='feedback',cause!='permission',True,True)
        assert g.state=='FAULT'
        assert g.step(13,.5,.5,0,0,True,True,True,True,True)==(0,0,None)
