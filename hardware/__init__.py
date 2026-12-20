"""Hardware abstraction stubs for sensors and actuators."""

class SensorBase:
    def read(self):
        raise NotImplementedError

class ActuatorBase:
    def command(self, *args):
        raise NotImplementedError

class DummyLidar(SensorBase):
    def read(self):
        return {"ranges": [1.0] * 360}

class DummyCamera(SensorBase):
    def read(self):
        return {"image": None, "shape": (480, 640, 3)}

class DummyMotor(ActuatorBase):
    def command(self, left: float, right: float):
        print(f"Motor command: L={left:.2f} R={right:.2f}")
