from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from app.analytics import BeltMotion, Counter, Geometry, ObjectVelocity
from app.config import Config
from app.video import Timestamps


@pytest.mark.parametrize("positions,expected", [
    ([10, 49, 51, 90, 90], 1),
    ([49, 50, 51, 50], 0),
    ([90, 51, 10], 0),
    ([90, 91, 96], 0),
    ([10, 90], 1),
    ([50, 50, 50], 0),
])
def test_crossings(positions, expected):
    config = Config()
    counter = Counter(Geometry(config, (101,101)), config)
    track = SimpleNamespace(id=1, side=None)
    for x in positions:
        counter.update(track, np.array([x,50]), True)
    assert len(counter.counted) == expected


def test_confirmation_gap_reset_and_multiple_tracks():
    config = Config()
    geometry = Geometry(config, (101,101))
    counter = Counter(geometry, config)
    for key in (1,2):
        track = SimpleNamespace(id=key, side=None)
        assert counter.update(track, np.array([10,50]), False) is None
        assert counter.update(track, np.array([80,50]), False) is None
        assert counter.update(track, np.array([85,50]), True) == "forward"
    assert counter.counted == {1,2}
    assert not Counter(geometry, config).counted


def test_reverse_policy():
    config = Config(count_reverse=True)
    counter = Counter(Geometry(config, (101,101)), config)
    track = SimpleNamespace(id=1, side=None)
    counter.update(track, np.array([90,50]), True)
    assert counter.update(track, np.array([10,50]), True) == "reverse"


def test_crossing_outside_line_endpoints():
    config = Config(line=((.5,.4),(.5,.6)))
    counter = Counter(Geometry(config,(101,101)),config)
    track = SimpleNamespace(id=1, side=None)
    assert counter.update(track,np.array([10,25]),True) is None
    assert counter.update(track,np.array([90,25]),True) is None
    assert not counter.counted


@pytest.mark.parametrize("speed", [25,0,-25])
def test_object_velocity(speed):
    clock = ObjectVelocity(200)
    assert clock.update(0, [0,0])[0] is None
    assert clock.update(0, [0,0])[0] is None
    clock.update(.046,[speed*.046,0])
    vector, confidence = clock.update(.17,[speed*.17,0])
    assert vector == pytest.approx([speed,0])
    assert confidence > 0
    assert clock.update(.18,[1000,0])[0] is None
    assert clock.update(1,[5,0])[0] is None


def test_geometry():
    with pytest.raises(ValidationError):
        Config(calibration_points=[(0,0)]*4,length_cm=200,width_cm=30)
    config = Config(calibration_points=[(0,0),(1,0),(1,1),(0,1)],length_cm=200,width_cm=30)
    geometry = Geometry(config,(101,101))
    assert geometry.unit == "cm/s"
    assert geometry.world([[50,50]])[0] == pytest.approx([100,15])


@pytest.mark.parametrize("dx", [0,4,-4])
def test_belt_translation(dx):
    config = Config(belt_roi=[(.1,.3),(.9,.3),(.9,.75),(.1,.75)])
    g = Geometry(config,(180,320))
    motion = BeltMotion(g,config)
    rng = np.random.default_rng(34)
    old = np.full(g.mask.shape, 110, np.uint8)
    old[35:153,20:300] = rng.integers(50,190,(118,280),dtype=np.uint8)
    cv2.circle(old,(8,8),6,255,-1)
    new = cv2.warpAffine(old, np.float32([[1,0,dx],[0,1,0]]), (320,180),
                        borderMode=cv2.BORDER_REPLICATE)
    new[60:100,110:170] = 255
    boxes = [[110,60,170,100]]
    assert motion.measure(old,0,boxes)["state"] == "INITIALIZING"
    result = motion.measure(new,.1,boxes)
    assert result["speed"] == pytest.approx(dx*10, abs=1.5)
    assert result["state"] == ("STOPPED" if dx == 0 else "REVERSE" if dx < 0 else "RUNNING")


def test_textureless_belt():
    config=Config()
    motion=BeltMotion(Geometry(config,(180,320)),config)
    frame = np.full((180,320),127,np.uint8)
    motion.measure(frame,0,[])
    result = motion.measure(frame,.04,[])
    assert result["speed"] is None
    assert result["state"] == "UNKNOWN"


def test_belt_direction_change_and_outliers():
    config = Config(belt_smoothing=.15)
    g = Geometry(config,(200,360))
    motion = BeltMotion(g,config)
    rng = np.random.default_rng(20)
    image = rng.integers(40,200,g.mask.shape,dtype=np.uint8)
    foreign = rng.integers(20,240,(36,48),dtype=np.uint8)
    result = None
    for index, position in enumerate([0,4,8,4,0,-4]):
        frame = cv2.warpAffine(image,np.float32([[1,0,position],[0,1,0]]),
                               (360,200),borderMode=cv2.BORDER_REPLICATE)
        top = 64+index*7
        frame[top:top+36,150:198] = foreign
        result = motion.measure(frame,index*.1,[])
        if index == 2:
            assert result["speed"] == pytest.approx(40,abs=2)
    assert result["state"] == "REVERSE"
    assert result["speed"] == pytest.approx(-40,abs=2)


def test_timestamps():
    clock = Timestamps(25)
    assert clock.file(500,0) == 0
    assert clock.file(550,1) == pytest.approx(.05)
    assert clock.file(550,2) == pytest.approx(.09)
    assert clock.file(650,3) == pytest.approx(.15)
    clock = Timestamps(0)
    clock.file(0,0)
    with pytest.raises(ValueError):
        clock.file(0,1)

