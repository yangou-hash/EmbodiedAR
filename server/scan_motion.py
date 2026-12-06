import math
import time
from collections import deque

import numpy as np
from scipy.spatial import ConvexHull

from .drop_recovery import DropRecovery, GripLost, return_arm
from .workspace import CONFIG, from_sim, to_sim
from .v1 import on_workbench, reachable


class RetryGrasp(Exception):
    pass


class JawContacts:
    def __init__(self, body, axis):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools

        self.force = [0., 0.]
        self.axis = axis / np.linalg.norm(axis)
        self.moment = np.zeros((2, 3))
        self.patches = deque(maxlen=8)
        self.body = str(body.prim_path)
        self.path = PhysicsSchemaTools.intToSdfPath
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self.receive)

    def receive(self, headers, data):
        for header in headers:
            if not header.num_contact_data:
                continue
            a, b = str(self.path(header.actor0)), str(self.path(header.actor1))
            other = b if a == self.body else a if b == self.body else ""
            if other not in ("/World/Franka/panda_leftfinger", "/World/Franka/panda_rightfinger"):
                continue
            index = int(other.endswith("rightfinger"))
            first = header.contact_data_offset
            for entry in data[first:first + header.num_contact_data]:
                # Contact with the top of an object can load both fingers
                # while the jaws remain wide open. Count pressure directed
                # across the opposing pads.
                if abs(np.dot(entry.normal, self.axis)) < .65:
                    continue
                force = 60. * abs(np.dot(entry.impulse, self.axis))
                self.force[index] += force
                self.moment[index] += force * np.asarray(entry.position)

    def begin_step(self):
        self.force[:] = [0., 0.]
        self.moment.fill(0.)

    def record_patch(self):
        if min(self.force) >= 1.5:
            self.patches.append((self.moment / np.asarray(self.force)[:, None]).mean(axis=0))

    def close(self):
        self.subscription = None


def supported_hull(vertices):
    low, high = vertices[:, 2].min(), vertices[:, 2].max()
    foot = vertices[vertices[:, 2] <= low + min(.018, .24 * (high - low))].copy()
    foot[:, 2] = low
    points = np.concatenate((vertices, foot))
    hull = ConvexHull(points)
    center = np.array([*np.median(foot[:, :2], axis=0), low + .32 * (high - low)])
    # USD collision meshes need outward winding.
    faces = hull.simplices.copy()
    normals = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    reverse = (normals * hull.equations[:, :3]).sum(axis=1) < 0
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    used, reindexed = np.unique(faces, return_inverse=True)
    return points[used], reindexed.reshape(-1, 3), center


def contact_grasp(points, base_yaw, request=None, mass_center=None, attempt=0):
    """Choose a top-down parallel-jaw grasp on cross sections of the collision hull."""
    low, high = points[:, 2].min(), points[:, 2].max()
    hull = ConvexHull(points)
    faces = hull.simplices
    a = points[faces.ravel()]
    b = points[faces[:, [1, 2, 0]].ravel()]
    span = b - a
    fractions = [request["height_fraction"]] if request else [.49, .58, .43, .65, .36, .72]
    yaws = (np.radians([request["yaw_deg"]]) if request else
            np.radians(base_yaw + np.linspace(-90, 90, 37)))
    directions = np.array([np.cos(yaws), np.sin(yaws)])
    tangents = np.array([-np.sin(yaws), np.cos(yaws)])
    balance = np.median(points[:, :2], axis=0)
    if mass_center is not None:
        # Keep the contact search centered on the body geometry. The lower
        # center of mass used for support should only gently bias the pinch.
        balance = .75 * balance + .25 * mass_center[:2]
    candidates = []
    for fraction in fractions:
        height = max(low + .014, low + fraction * (high - low))
        if height >= high - .002:
            height = (low + high) * .5
        sections = []
        for z in (height - .008, height, height + .008):
            crossing = (np.minimum(a[:, 2], b[:, 2]) < z) & (np.maximum(a[:, 2], b[:, 2]) > z)
            if crossing.any():
                t = (z - a[crossing, 2]) / span[crossing, 2]
                section = (a[crossing] + span[crossing] * t[:, None])[:, :2]
                sections.append(section[ConvexHull(section).vertices])
        if len(sections) < 2:
            continue
        upper_points = np.vstack((sections[0], points[points[:, 2] >= height - .008, :2]))
        approach_outline = upper_points[ConvexHull(upper_points).vertices]
        for yaw, normal, tangent in zip(yaws, directions.T, tangents.T):
            axes = np.column_stack((normal, tangent))
            slices = [section @ axes for section in sections]
            approach = approach_outline @ axes
            anchor = balance @ tangent
            # Long, tapered bodies can offer opposing faces away from their
            # midpoint. Keep the pad inside the common section across heights.
            inner = max(section[:, 1].min() for section in slices)
            outer = min(section[:, 1].max() for section in slices)
            strips = list(anchor + np.array([0., -.009, .009, -.018, .018]))
            reach = min(.040, .30 * (outer - inner))
            if reach > .022:
                strips.extend(s for s in (anchor-reach, anchor+reach) if inner+.008 <= s <= outer-.008)
            for strip in strips:
                edges = [jaw_span(section, strip) for section in slices]
                if any(edge is None for edge in edges):
                    continue
                left, right = np.asarray(edges).T
                width = float(right.max() - left.min())
                # The Panda opens to 80 mm. Reserve 2 mm of clearance per pad.
                if not .012 <= width <= .076:
                    continue
                mid = (right.max() + left.min()) * .5
                swept = jaw_span(approach, strip)
                if swept is None or max(mid - swept[0], swept[1] - mid) > .039:
                    continue
                center = normal * mid + tangent * strip
                # The pad must meet the same region at each height. Strongly
                # sloping or offset contacts tend to squeeze the object down.
                slope = np.ptp(left) + np.ptp(right)
                score = (.85 * slope + width * .12 + 1.9 * np.linalg.norm(center - balance) +
                         .034 * abs(fraction - .53) + .007 * abs(yaw - math.radians(base_yaw)))
                candidates.append((score, (width, float(yaw), np.array([*center, height]))))
    distinct = []
    for _, pose in sorted(candidates, key=lambda item: item[0]):
        if any(abs(pose[2][2] - prior[2][2]) < .010 and
               abs(math.remainder(pose[1] - prior[1], math.pi)) < .30 for prior in distinct):
            continue
        if len(distinct) == attempt:
            return pose
        distinct.append(pose)
    if candidates:
        raise RetryGrasp("已试过可用的夹持面。请调整抓取位姿。")
    raise RetryGrasp("按当前模型尺寸和夹持高度，未找到跨度在 12–76 mm 内的双侧接触面。")


def jaw_span(section, strip):
    """Intersect a convex section with a strip the width of the Panda pads."""
    low, high = strip - .008, strip + .008
    x, y = section.T
    x1, y1 = np.roll(section, -1, axis=0).T
    values = [x[(low <= y) & (y <= high)]]
    for limit in (low, high):
        cross = ((y < limit) & (y1 > limit)) | ((y > limit) & (y1 < limit))
        values.append(x[cross] + (limit - y[cross]) / (y1[cross] - y[cross]) * (x1[cross] - x[cross]))
    values = np.concatenate(values)
    return (values.min(), values.max()) if len(values) else None


def run_scan_motion(sim, task_id, state, cube, start, target, start_joints=None):
    attempts = 1 if state.get("grasp") else 5
    reason = "没有找到稳定的夹持位置"
    source = start
    recovery = DropRecovery(sim, task_id, cube)
    if sim.drop and sim.drop.model_id == recovery.model_id:
        recovery.source = sim.drop.source
    if start_joints is not None:
        recovery.start_joints = start_joints
    for attempt in range(attempts):
        try:
            result = _try_scan_motion(sim, task_id, state, cube, source, target, attempt, recovery)
            if result and (result["position_error_m"] > CONFIG["success_tolerance_m"] or
                           result["placement_height_error_m"] > .018):
                raise GripLost("模型释放后未稳定落在目标处")
            return result
        except GripLost as error:
            recovery.recover(str(error))
            return None
        except RetryGrasp as error:
            reason = str(error)
            source = recovery.source[0] if sim.drop and sim.drop.model_id == recovery.model_id else cube.get_world_pose()[0].copy()
            uvw = from_sim(source)
            if (uvw[2] < 0 or not reachable(uvw[:2], sim.store.robot_pose) or
                    not on_workbench(uvw[:2], sim.store.scan["dimensions_m"])):
                break
        except (ValueError, RuntimeError) as error:
            if not recovery.started:
                raise
            reason = str(error)
            break
        finally:
            sim.grip_joint.GetJointEnabledAttr().Set(False)
    result = {}
    if recovery.started:
        if np.linalg.norm(cube.get_world_pose()[0] - recovery.source[0]) > .025:
            recovery.recover("物体已离开抓取位置")
            return None
        result = return_arm(sim, task_id, recovery.start_joints, "抓取未完成，正在松开夹爪并回位")
        reason += " 机械臂已回到抓取前的位置。" if result["returned"] else " 机械臂尚未完成回位。"
    cancelled = sim.store.was_cancelled(task_id)
    sim.store.publish(task_id, status="CANCELLED" if cancelled else "FAILED", phase="STOP" if cancelled else "GRASP",
                      progress=100, message=reason, result=result, **sim.snapshot())
    return None


def _try_scan_motion(sim, task_id, state, cube, start, target, attempt, recovery):
    from isaacsim.core.utils.rotations import euler_angles_to_quat, quat_to_rot_matrix, rot_matrix_to_quat
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.robot.manipulators.examples.franka.controllers.rmpflow_controller import RMPFlowController
    from isaacsim.robot_motion.motion_generation import ArticulationKinematicsSolver, LulaKinematicsSolver
    from isaacsim.robot_motion.motion_generation import interface_config_loader
    from pxr import Gf, UsdGeom

    store, robot = sim.store, sim.robot
    basis = np.asarray(sim.work_basis)
    initial_q = recovery.source[1] if sim.drop and sim.drop.model_id == recovery.model_id else cube.get_world_pose()[1]
    body_to_table = basis.T @ quat_to_rot_matrix(initial_q) @ basis
    hull = sim.scan_collider @ body_to_table.T
    width, yaw, relative = contact_grasp(hull, store.robot_pose["yaw_deg"], state.get("grasp"),
                                        body_to_table @ sim.scan_mass_center, attempt)
    orientation = euler_angles_to_quat(np.array([0., np.pi, yaw]))
    pickup = start + basis @ relative
    destination = np.array([target[0], target[1], start[2]]) + basis @ relative
    destination[2] += .002
    floor = to_sim(0, 0)[2]
    clearance = max(pickup[2] + .115, floor + .19)
    route = np.array([to_sim(*point) for point in state.get("trajectory_uvw_m", [])], dtype=float).reshape(-1, 3)
    if len(route) and (route[:, 2] < pickup[2] + .058).any():
        raise ValueError("曲线高度太低，搬运中物体会碰桌面。请抬高轨迹。")
    start_air, end_air = pickup.copy(), destination.copy()
    start_air[2] = end_air[2] = clearance
    if len(route):
        start_air[2] = max(clearance, route[0, 2])
        end_air[2] = max(clearance, route[-1, 2])

    controller = RMPFlowController("scan_cartesian", robot)
    kinematics = LulaKinematicsSolver(**interface_config_loader.load_supported_lula_kinematics_solver_config("Franka"))
    kinematics.set_robot_base_pose(*robot.get_world_pose())
    ik = ArticulationKinematicsSolver(robot, kinematics, "right_gripper")
    # The green sector is a nominal planar envelope. Test the actual wrist
    # orientation and lift height before moving or removing a previous drop.
    for waypoint in (pickup, start_air, *route, end_air, destination):
        _, possible = ik.compute_inverse_kinematics(waypoint, orientation, .004, .035)
        if not possible:
            raise ValueError("当前夹爪朝向或搬运高度在该位置无逆解。请调整底座、落点或轨迹。")
    if sim.drop:
        sim.drop.clear_for_grasp()
    recovery.started = True
    fingers = np.array([robot.get_dof_index(name) for name in ("panda_finger_joint1", "panda_finger_joint2")])
    hand = sim.links["panda_hand"]
    arm_target = pickup
    step = 0
    lifted = 0.
    closed_width = None
    minimum_width = .08
    carry_deviation = 0.
    gripped_offset = None
    offset_in_hand = None
    releasing = False
    trace = []

    def tcp():
        matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(hand))
        return matrix[3, :3] + .100 * matrix[2, :3]

    def publish(phase, progress, message):
        store.publish(task_id, status="RUNNING", phase=phase, progress=progress,
                      message=message, **sim.snapshot())

    def tick(phase, progress, message, finger_width=None):
        nonlocal step, lifted, minimum_width, carry_deviation
        started = time.monotonic()
        if store.was_cancelled(task_id):
            robot.apply_action(ArticulationAction(joint_positions=robot.get_joint_positions()))
            store.publish(task_id, status="CANCELLED", phase="STOP", progress=progress,
                          message="仿真已停止", **sim.snapshot())
            return False
        if step % 5 == 0:
            publish(phase, progress, message)
        if phase == "PRE_GRASP":
            action = controller.forward(arm_target, orientation)
        else:
            action, converged = ik.compute_inverse_kinematics(arm_target, orientation, .002, .018)
            if not converged:
                if offset_in_hand is not None and lifted > .012:
                    raise GripLost("搬运位姿不可达，夹爪已释放模型")
                if phase == "APPROACH":
                    raise RetryGrasp("夹爪无法到达该抓取位姿。请调整朝向或移动机械臂底座。")
                raise ValueError("轨迹中的位姿无法到达。请调整轨迹高度、夹爪朝向或底座位置。")
        robot.apply_action(action)
        if finger_width is not None:
            robot.apply_action(ArticulationAction(joint_positions=np.full(2, finger_width / 2), joint_indices=fingers))
        sim.tick()
        center = cube.get_world_pose()[0]
        if phase in ("PRE_GRASP", "APPROACH", "GRASP", "RETRY_GRASP"):
            if np.linalg.norm(center - recovery.source[0]) > .025:
                raise GripLost("物体在夹稳前被碰离抓取位置")
        lifted = max(lifted, float(center[2] - start[2]))
        if phase in ("LIFT", "TRANSFER"):
            minimum_width = min(minimum_width, float(sum(robot.gripper.get_joint_positions())))
        if offset_in_hand is not None:
            recovery.sample()
            hand_pose = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(hand))
            expected_offset = hand_pose[:3, :3].T @ offset_in_hand
            tool = hand_pose[3, :3] + .100 * hand_pose[2, :3]
            error = float(np.linalg.norm(tool - center - expected_offset))
            if phase == "TRANSFER":
                carry_deviation = max(carry_deviation, error)
            if lifted > .012 and error > .042:
                raise GripLost("模型在夹持过程中滑脱")
        if phase == "TRANSFER" and step % 7 == 0:
            tool = tcp()
            trace.append([round(float(x), 4) for x in from_sim(tool)])
        if releasing:
            recovery.sample()
            if np.linalg.norm(center[:2] - target[:2]) > CONFIG["success_tolerance_m"] + .008:
                raise GripLost("模型在松开夹爪时偏离落点")
        step += 1
        if sim.camera is not None:
            time.sleep(max(0., .012 - (time.monotonic() - started)))
        return True

    def move(phase, progress, message, points, speed, fingers_width=None, settle=16):
        nonlocal arm_target
        points = np.vstack(points)
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        distances = np.r_[0., np.cumsum(lengths)]
        frames = max(1, math.ceil(distances[-1] / speed * 60 * 1.55))
        publish(phase, progress, message)
        for frame in range(1, frames + settle + 1):
            t = min(frame / frames, 1.)
            arc = distances[-1] * t * t * (3. - 2. * t)
            arm_target = np.array([np.interp(arc, distances, points[:, i]) for i in range(3)])
            if not tick(phase, progress, message, fingers_width):
                return False
        return True

    def reopen_and_retreat(message):
        nonlocal arm_target
        arm_target = tcp()
        # Clear the fingertips before lifting so a missed pinch cannot hook
        # the model on its way out.
        for _ in range(24):
            if not tick("RETRY_GRASP", 43, message, .08):
                return False
        return move("RETRY_GRASP", 43, message, [arm_target, start_air], .20, .08, settle=24)

    position = tcp()
    arm_target = position
    above = position.copy()
    above[2] = max(position[2], start_air[2])
    if not move("PRE_GRASP", 12, "移动至抓取点上方", [position, above, start_air], .47, .08):
        return
    if not move("APPROACH", 24, "下降并对准夹持面", [start_air, pickup], .20, .08, settle=25):
        return
    if np.linalg.norm(tcp() - pickup) > .018:
        raise RetryGrasp("夹爪无法到达该抓取位姿。请调整朝向或移动机械臂底座。")
    if np.linalg.norm(cube.get_world_pose()[0] - start) > .025:
        raise RetryGrasp("接近时触碰到模型。请尝试更高的夹持位置。")
    jaw_axis = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(hand))[1, :3]
    contacts = JawContacts(cube, jaw_axis)
    try:
        commanded, contact_force, sustained = settle_grasp(tick, contacts, width)
    finally:
        contacts.close()
    if commanded is None:
        return
    if min(contact_force) < 1.:
        if reopen_and_retreat("未夹住模型，松开并重新选择接触面"):
            raise RetryGrasp("两侧夹爪未同时接触模型。请重新选夹持面，或恢复默认自动寻找接触点。")
        return
    closed_width = float(sum(robot.gripper.get_joint_positions()))
    center, current_q = cube.get_world_pose()
    gripped_offset = tcp() - center
    offset_in_hand = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(hand))[:3, :3] @ gripped_offset
    supported = bool(sustained and .010 < closed_width < .079 and contacts.patches
                     and np.linalg.norm(center - start) < .032)
    if supported:
        # Establish a breakable static-friction support at the measured grip
        # pose. Both finger colliders remain active, and neither body moves
        # when the joint is enabled because their anchor frames already agree.
        hand_world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(hand))
        body_rotation = quat_to_rot_matrix(current_q)
        contact_center = np.median(contacts.patches, axis=0)
        hand_anchor = hand_world[:3, :3] @ (contact_center - hand_world[3, :3])
        local_anchor = body_rotation.T @ (contact_center - center)
        w, x, y, z = rot_matrix_to_quat(body_rotation.T @ hand_world[:3, :3].T)
        joint = sim.grip_joint
        from omni.physx import get_physx_simulation_interface

        physics = get_physx_simulation_interface()
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*hand_anchor))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(*local_anchor))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
        # USD notifications are buffered by PhysX. Both anchor frames must
        # reach the backend before it can enable the breakable constraint.
        physics.flush_changes()
        joint.GetJointEnabledAttr().Set(True)
        physics.flush_changes()
    if supported:
        # Once the bilateral grip is established, keep a small preload.
        # Continuing to squeeze a tapered surface at the settling command
        # can eject it as soon as its weight leaves the table.
        commanded = max(commanded, closed_width - .006)
    if not move("LIFT", 48, "抬起并确认模型被夹持", [pickup, start_air], .16, commanded, settle=13):
        return
    center = cube.get_world_pose()[0]
    if center[2] < start[2] + .065 or np.linalg.norm((tcp() - center) - gripped_offset) > .042:
        if lifted > .012:
            raise GripLost("模型抬起后滑脱")
        offset_in_hand = None
        sim.grip_joint.GetJointEnabledAttr().Set(False)
        if reopen_and_retreat("夹持未稳定，松开并重新选择接触面"):
            raise RetryGrasp("两侧均有接触，抬升时滑脱。请重新选夹持面，或恢复默认自动寻找接触点。")
        return
    if not move("TRANSFER", 65, "沿轨迹搬运夹住的模型", [start_air, *route, end_air], .35, commanded):
        return
    # A thin or asymmetric scan can rotate a little inside the pads. Correct
    # that rotation while still in the air before putting the base on the table.
    center, current_q = cube.get_world_pose()
    correction = quat_to_rot_matrix(initial_q) @ quat_to_rot_matrix(current_q).T
    correction_angle = math.acos(float(np.clip((np.trace(correction) - 1) / 2, -1, 1)))
    if correction_angle > 1.18:
        raise GripLost("模型在夹爪中转动过大，已松开夹爪")
    if correction_angle > .035:
        tool_offset = tcp() - center
        initial_orientation = orientation.copy()
        corrected_q = rot_matrix_to_quat(correction @ quat_to_rot_matrix(orientation))
        if np.dot(orientation, corrected_q) < 0:
            corrected_q *= -1
        for frame in range(1, 59):
            t = min(1., frame / 43.)
            t = t * t * (3 - 2 * t)
            orientation = (1 - t) * initial_orientation + t * corrected_q
            orientation /= np.linalg.norm(orientation)
            arm_target = center + ((1 - t) * tool_offset + t * (correction @ tool_offset))
            if not tick("ALIGN_PLACE", 77, "调整模型姿态，准备平稳放置", commanded):
                return

    center, placing_q = cube.get_world_pose()
    tool = tcp()
    bottom = np.min((sim.scan_collider @ basis.T @ quat_to_rot_matrix(placing_q).T)[:, 2])
    destination = np.array([target[0], target[1], floor - bottom + .002]) + tool - center
    approach = destination.copy()
    approach[2] += .042
    if not move("PLACE", 81, "下降到落点", [tool, approach], .17, commanded):
        return
    if not move("PLACE", 84, "让模型与桌面接触", [approach, destination], .085, commanded, settle=15):
        return
    offset_in_hand = None
    sim.grip_joint.GetJointEnabledAttr().Set(False)
    if supported:
        physics.flush_changes()
    releasing = True
    for frame in range(36):
        opening = commanded + (.08 - commanded) * min(1., frame / 24.)
        if not tick("PLACE", 87, "张开夹爪，释放模型", opening):
            return
    if not move("RETREAT", 94, "夹爪离开模型", [destination, approach, end_air], .35, .08):
        return
    final = cube.get_world_pose()[0]
    error = float(np.linalg.norm(target[:2] - final[:2]))
    return {"position_error_m": round(error, 5), "lift_height_m": round(lifted, 5),
            "object_sim_xyz_m": [round(float(value), 5) for value in final], "grasp_width_m": round(closed_width, 5),
            "minimum_carry_width_m": round(minimum_width, 5), "trajectory_trace_uvw_m": trace,
            "carry_offset_error_m": round(carry_deviation, 5),
            "grasp_contact_force_n": [round(float(force), 2) for force in contact_force],
            "grasp_stabilized": supported,
            "placement_height_error_m": round(abs(final[2] - target[2]), 5)}


def settle_grasp(tick, contacts, width):
    goal = max(.008, width - .010)
    minimum = max(.008, width * .30)
    peak = [0., 0.]
    load = np.zeros(2)
    recent_contact = deque(maxlen=10)
    for frame in range(84):
        if frame >= 43 and frame % 5 == 3 and min(load) < 4.:
            goal = max(minimum, goal - .003)
        opening = .08 + (goal - .08) * min(1., frame / 39.)
        contacts.begin_step()
        message = "保持两侧夹持压力" if min(load) >= 4. else "夹爪继续收紧，确认双侧接触"
        if not tick("GRASP", 36, message, opening):
            return None, peak, False
        contacts.record_patch()
        if min(contacts.force) > min(peak):
            peak = contacts.force.copy()
        load = load * .72 + np.asarray(contacts.force) * .28
        recent_contact.append(min(contacts.force) >= 1.5)
        sustained = recent_contact[-1] and sum(recent_contact) >= 7
        if frame >= 57 and sustained and min(load) >= 4.:
            return goal, peak, True
    return goal, peak, sustained
