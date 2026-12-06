"""Keep a dropped scan in the scene while PhysX settles it and the arm returns."""
import math
import time
from collections import deque

import numpy as np

from .workspace import from_sim


class GripLost(Exception):
    pass


def return_arm(sim, task_id, joints, message, observe=None):
    from isaacsim.core.utils.types import ArticulationAction

    robot = sim.robot
    start = robot.get_joint_positions().copy()
    target = joints.copy()
    fingers = [robot.get_dof_index(name) for name in ("panda_finger_joint1", "panda_finger_joint2")]
    arm = [i for i in range(len(start)) if i not in fingers]
    limits = robot.dof_properties
    target[fingers] = np.clip(robot.gripper.joint_opened_positions, limits["lower"][fingers], limits["upper"][fingers])
    distance = np.max(np.abs(target[arm] - start[arm]))
    frames = max(12, math.ceil(1.5 * distance / 1.25 * 60))
    for i in range(16 + frames + 150):
        if sim.store.was_cancelled(task_id):
            robot.apply_action(ArticulationAction(joint_positions=robot.get_joint_positions()))
            break
        began = time.monotonic()
        t = min(1., max(0., (i - 15) / frames))
        positions = start + (target - start) * (t*t*(3 - 2*t))
        positions[fingers] = target[fingers]
        robot.apply_action(ArticulationAction(joint_positions=positions))
        sim.tick()
        if observe:
            observe()
        if i % 3 == 0:
            sim.store.publish(task_id, status="RUNNING", phase="RETURNING", progress=92,
                              message=message, **sim.snapshot())
        if i >= 15 + frames:
            delta = np.abs(robot.get_joint_positions() - target)
            if delta[arm].max() <= .025 and delta[fingers].max() <= .005:
                break
        time.sleep(max(0., 1/60 - (time.monotonic() - began)))
    actual = robot.get_joint_positions()
    error = float(np.max(np.abs(actual[arm] - target[arm])))
    return {"returned": bool(error <= .025 and np.max(np.abs(actual[fingers] - target[fingers])) <= .005),
            "return_joint_error_rad": round(error, 5)}


class DropRecovery:
    def __init__(self, sim, task_id, body):
        self.sim = sim
        self.body = body
        self.task_id = task_id
        self.source = tuple(value.copy() for value in body.get_world_pose())
        self.start_joints = sim.robot.get_joint_positions().copy()
        self.model_id = sim.store.scan["model_id"]
        self.frame = 0
        self.samples = deque(maxlen=14)
        self.retained = False
        self.settled = False
        self.started = False

    def sample(self):
        self.frame += 1
        center, q = self.body.get_world_pose()
        uvw = [round(float(value), 5) for value in from_sim(center)]
        self.pose = {"center_uvw_m": uvw, "sim_quaternion_wxyz": np.round(q, 6).tolist()}
        self.samples.append([self.frame, *uvw, *self.pose["sim_quaternion_wxyz"]])

    def public(self):
        return {**self.pose, "model_id": self.model_id, "task_id": self.task_id,
                "source_uvw_m": [float(x) for x in from_sim(self.source[0])], "settled": bool(self.settled),
                "samples": list(self.samples)}

    def recover(self, reason):
        from isaacsim.core.utils.types import ArticulationAction

        sim, robot = self.sim, self.sim.robot
        sim.grip_joint.GetJointEnabledAttr().Set(False)
        self.sample()
        self.samples = list(self.samples)
        sim.drop = self
        with sim.store.lock:
            sim.store.drop_mesh = (self.task_id, sim.store.scan_mesh)
        hold = robot.get_joint_positions().copy()
        fingers = [robot.get_dof_index(name) for name in ("panda_finger_joint1", "panda_finger_joint2")]
        hold[fingers] = robot.gripper.joint_opened_positions

        def step(positions, phase, progress, message, index):
            started = time.monotonic()
            robot.apply_action(ArticulationAction(joint_positions=positions))
            sim.tick()
            if not self.settled:
                self.sample()
            if index % 3 == 0:
                sim.store.publish(self.task_id, status="RUNNING", phase=phase, progress=progress,
                                  message=message, **sim.snapshot())
            time.sleep(max(0., 1 / 60 - (time.monotonic() - started)))

        stable = 0
        # Include a resting interval so the impact is visible even on a slower LAN.
        for i in range(360):
            step(hold, "DROPPING", 86, "模型滑脱，正在落下", i)
            slow = (np.linalg.norm(self.body.get_linear_velocity()) < .012 and
                    np.linalg.norm(self.body.get_angular_velocity()) < .14)
            stable = stable + 1 if slow else 0
            if i >= 24 and stable >= 12:
                self.settled = True
                break
        # In ordinary drops the object has settled before the arm moves. It can
        # continue rolling under physics while the arm returns.
        result = return_arm(sim, self.task_id, self.start_joints, "保留模型，机械臂正在回到抓取前的位置",
                            None if self.settled else self.sample)
        self.sample()
        self.settled = (np.linalg.norm(self.body.get_linear_velocity()) < .012 and
                        np.linalg.norm(self.body.get_angular_velocity()) < .14)
        cancelled = sim.store.was_cancelled(self.task_id)
        message = reason + "，已保留模型。" + ("机械臂已回到抓取前的位置。" if result["returned"] else
            "机械臂回位已停止。" if cancelled else "机械臂尚未到达抓取前的位置。")
        sim.store.publish(self.task_id, status="CANCELLED" if cancelled else "FAILED", phase="DROPPED",
                          progress=100, message=message, result={"dropped": True, "reason": reason,
                          **result}, **sim.snapshot())

    def retain_visual(self):
        """A scene import/reset can replace the rigid body before the next grasp."""
        if self.retained:
            return
        from pxr import Gf, Sdf, UsdGeom

        sim = self.sim
        center, q = self.body.get_world_pose()
        root = UsdGeom.Xform.Define(sim.stage, "/World/DroppedScan")
        root.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
        root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(q[0]), Gf.Vec3d(*map(float, q[1:]))))
        layer = sim.stage.GetRootLayer()
        if not Sdf.CopySpec(layer, Sdf.Path(self.body.prim_path + "/Visual"),
                            layer, root.GetPath().AppendChild("Visual")):
            raise RuntimeError("无法保留掉落模型的外观")
        self.body.set_visibility(False)
        self.retained = True
        self.body = None

    def observe_idle(self):
        if self.sim.world.current_time_step_index % 5:
            return
        self.sample()
        if len(self.samples) > 720:
            self.samples = self.samples[-360:]
        self.settled = (np.linalg.norm(self.body.get_linear_velocity()) < .008 and
                        np.linalg.norm(self.body.get_angular_velocity()) < .09)
        self.sim.store.publish(**self.sim.snapshot())

    def clear_for_grasp(self):
        sim = self.sim
        if self.retained:
            sim.stage.RemovePrim("/World/DroppedScan")
        if sim.store.scan["model_id"] == self.model_id:
            body = sim.scan_body
            body.set_world_pose(position=self.source[0], orientation=self.source[1])
            body.set_linear_velocity(np.zeros(3))
            body.set_angular_velocity(np.zeros(3))
            body.set_visibility(True)
        sim.drop = None
        with sim.store.lock:
            sim.store.drop_mesh = None
