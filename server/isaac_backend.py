import io
import math
import traceback
from queue import Empty

from .robot_visual import robot_geometry, robot_transforms
from .v1 import on_workbench, reachable, workspace_outline
from .workspace import CONFIG, from_sim, to_sim


FRANKA = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/4.5/Isaac/Robots/Franka/franka.usd"
)


def run_isaac(args, store, stopping):
    from isaacsim import SimulationApp

    width, height = (160, 100) if args.no_camera and not args.gui else (960, 600)
    app = SimulationApp({
        "headless": not args.gui, "renderer": "RaytracedLighting", "multi_gpu": False,
        "active_gpu": args.gpu,
        "width": width, "height": height, "anti_aliasing": 0, "samples_per_pixel_per_frame": 1,
        "extra_args": ["--/rtx-transient/resourcemanager/enableTextureStreaming=false"],
    })
    try:
        simulation = TableSimulation(args, store)
        store.publish(ready=True, **simulation.snapshot())
        while app.is_running() and not stopping.is_set():
            try:
                task_id, command = store.commands.get_nowait()
            except Empty:
                if simulation.drop and not simulation.drop.retained and not simulation.drop.settled:
                    simulation.drop.observe_idle()
                if simulation.camera is None:
                    simulation.world.step(render=args.gui)
                    stopping.wait(1 / 60)
                else:
                    simulation.tick()
                    stopping.wait(1 / 30)
                continue
            try:
                state = store.get(task_id)
                if command == "reset":
                    simulation.reset(task_id)
                elif command == "import_mesh":
                    simulation.import_scan(task_id, store.scene_payload)
                elif command == "move_robot":
                    simulation.move_robot(task_id, store.scene_payload)
                elif command == "home_arm":
                    simulation.home_arm(task_id)
                elif command == "extract_mesh":
                    simulation.extract_scan(task_id, state, store.scene_payload)
                else:
                    simulation.execute(task_id, state)
            except Exception as error:
                traceback.print_exc()
                store.publish(task_id, status="FAILED", phase="FAILED", message=str(error)[:250])
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


class TableSimulation:
    def __init__(self, args, store):
        import numpy as np
        from PIL import Image
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import FixedCuboid, VisualCuboid
        from isaacsim.core.utils.stage import get_current_stage
        from isaacsim.core.utils.viewports import set_camera_view
        from isaacsim.robot.manipulators.examples.franka import Franka
        from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

        self.np = np
        self.image = Image
        self.store = store
        self.args = args
        self.links = {}
        self.drop = None
        self.work_basis = CONFIG["sim_basis"]
        self.world = World(stage_units_in_meters=1.0, physics_dt=1 / 60, rendering_dt=1 / 60)
        scene = self.world.scene
        if args.no_camera and not args.gui:
            scene.add(FixedCuboid("/World/Ground", name="ground", position=np.array([0, 0, -.03]),
                                  scale=np.array([50, 50, .06])))
        else:
            scene.add_default_ground_plane()
        top = CONFIG["sim_origin_m"][2]
        (u0, u1), (v0, v1) = CONFIG["v1_target_bounds_m"]
        bench_center = to_sim((u0 + u1) / 2, (v0 + v1) / 2, -.035)
        bench_size = [v1 - v0, u1 - u0, .07]
        scene.add(FixedCuboid("/World/Workbench", name="workbench", position=np.array(bench_center),
                              scale=np.array(bench_size), color=np.array([0.24, 0.28, 0.33])))
        for i, (x, y) in enumerate(((-0.13, -0.28), (-0.13, 0.28), (0.83, -0.28), (0.83, 0.28))):
            scene.add(FixedCuboid(f"/World/Leg{i}", name=f"table_leg_{i}", position=np.array([x, y, (top - .07) / 2]),
                                  scale=np.array([.055, .055, top - .07]), color=np.array([.19, .23, .27])))
        self.robot = scene.add(Franka("/World/Franka", usd_path=args.franka_usd or FRANKA,
                                       position=np.array(to_sim(*store.robot_pose["uv_m"])),
                                       name="franka"))
        self.scan_body = None

        def decoration(name, u, v, du, dv, color):
            return scene.add(VisualCuboid(f"/World/{name}", name=name, position=np.array(to_sim(u, v, .001)),
                                          scale=np.array([dv, du, .002]), color=np.array(color)))

        self.outline = UsdGeom.BasisCurves.Define(get_current_stage(), "/World/Reach")
        self.outline.CreateTypeAttr("linear")
        self.outline.CreateWrapAttr("periodic")
        self.outline.CreateWidthsAttr([.004])
        self.outline.SetWidthsInterpolation("constant")
        self.outline.CreateDisplayColorAttr([(.11, .72, .55)])
        self.update_outline(store.robot_pose)
        decoration("BlueTray", *CONFIG["tray_uv_m"], .06, .09, [.03, .24, .66])
        self.target = decoration("Target", 0, 0, .043, .043, [.1, .94, .43])
        self.target.set_visibility(False)

        stage = get_current_stage()
        self.stage = stage
        for prim in stage.Traverse():
            if (str(prim.GetPath()).startswith("/World/Franka/") and
                    prim.GetName() in ("panda_finger_joint1", "panda_finger_joint2")):
                drive = UsdPhysics.DriveAPI.Get(prim, "linear")
                if drive:
                    drive.CreateStiffnessAttr(3000.)
                    drive.CreateDampingAttr(100.)
                    drive.CreateMaxForceAttr(32.)
        light = UsdLux.DomeLight.Define(stage, "/World/Fill")
        light.CreateIntensityAttr(380)
        key = UsdLux.DistantLight.Define(stage, "/World/Key")
        key.CreateIntensityAttr(1650)
        UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(38, -25, -30))
        eye = np.array([1.20, -1.03, 1.70])
        look = np.array([0.37, 0.0, .97])
        self.camera = None
        if not args.no_camera:
            from isaacsim.sensors.camera import Camera

            self.camera = Camera(prim_path="/World/WorkbenchCamera", position=eye,
                                 resolution=(800, 500), frequency=15)
            lens = UsdGeom.Camera(self.camera.prim)
            lens.GetFocalLengthAttr().Set(27.5)
            lens.GetHorizontalApertureAttr().Set(36.0)
            lens.GetVerticalApertureAttr().Set(22.5)
            self.camera.set_world_pose(orientation=self.camera_orientation(eye, look), camera_axes="usd")
        if args.gui:
            set_camera_view(eye, look)
        self.world.reset()
        if self.camera is not None:
            self.camera.initialize()
        self.store.robot_mesh, self.links = robot_geometry(stage, "/World/Franka", np)
        if len(self.links) < 8:
            raise RuntimeError(f"Franka AR geometry contains only {len(self.links)} links")
        stage.GetRootLayer().Export(str((args.output / "embodied_ar_table.usd").resolve()))
        self.open_gripper()
        for _ in range(35):
            self.tick()
        self.home_joints = self.robot.get_joint_positions().copy()

    def camera_orientation(self, eye, point):
        from isaacsim.core.utils.rotations import rot_matrix_to_quat

        np = self.np
        backward = eye - point
        backward /= np.linalg.norm(backward)
        right = np.cross([0, 0, 1], backward)
        right /= np.linalg.norm(right)
        return rot_matrix_to_quat(np.column_stack((right, np.cross(backward, right), backward)))

    def tick(self):
        frame = self.world.current_time_step_index % 7 == 0
        self.world.step(render=self.args.gui or (self.camera is not None and frame))
        if self.camera is not None and frame:
            image = self.camera.get_rgba()
            if image is not None and image.size and image[:, :, :3].any():
                buffer = io.BytesIO()
                self.image.fromarray(image[:, :, :3]).save(buffer, format="JPEG", quality=78)
                self.store.frame = buffer.getvalue()

    def snapshot(self):
        positions = {}
        gripper = float(sum(self.robot.gripper.get_joint_positions()))
        tip = self.robot.end_effector.get_world_pose()[0]
        links = robot_transforms(self.links, self.np, from_sim, CONFIG["sim_basis"])
        hand = links.get("panda_hand")
        tcp = [round(hand[12 + i] + .100 * hand[8 + i], 5) for i in range(3)] if hand else None
        scan_pose = None
        if (scan := self.scan_body) is not None:
            center, quaternion = scan.get_world_pose()
            positions["scan_object"] = [round(float(p), 5) for p in from_sim(center)[:2]]
            scan_pose = {"center_uvw_m": [round(float(p), 5) for p in from_sim(center)],
                         "sim_quaternion_wxyz": [round(float(p), 5) for p in quaternion],
                         "model_id": self.store.scan["model_id"]}
        return {
            "objects": positions,
            "robot_state": {
                "end_effector_position": [round(float(p), 5) for p in tip],
                "table_uvw_m": [round(float(p), 5) for p in from_sim(tip)],
                "gripper": "OPEN" if gripper >= .065 else "CLOSED",
                "gripper_width_m": round(gripper, 5),
                "arm_at_home": bool(self.np.max(self.np.abs(self.robot.get_joint_positions()[:7] -
                                                            self.home_joints[:7])) <= .025 and gripper >= .07),
                "links": links, "scan_pose": scan_pose, "tool_uvw_m": tcp,
                "dropped_scan": self.drop.public() if self.drop else None,
            },
        }

    def reset(self, task_id):
        self.store.publish(task_id, status="RUNNING", phase="RESET", progress=50, message="重置工作台")
        if self.drop:
            self.drop.retain_visual()
        self.world.reset()
        self.place_base(self.store.robot_pose)
        self.target.set_visibility(False)
        self.open_gripper()
        for _ in range(40):
            self.tick()
        self.store.publish(task_id, status="SUCCEEDED", phase="DONE", progress=100,
                           message="工作台已重置", **self.snapshot())

    def home_arm(self, task_id):
        from .drop_recovery import return_arm

        if getattr(self, "grip_joint", None):
            self.grip_joint.GetJointEnabledAttr().Set(False)
        result = return_arm(self, task_id, self.home_joints, "桌面已重新定位，机械臂正在回到初始姿态",
                            self.drop.observe_idle if self.drop and not self.drop.retained and not self.drop.settled else None)
        self.store.publish(task_id, status="SUCCEEDED" if result["returned"] else "FAILED", phase="HOME",
                           progress=100, result=result, message="机械臂已回到初始姿态" if result["returned"] else
                           "机械臂回位受阻，请检查仿真台面", **self.snapshot())

    def update_outline(self, pose):
        points = [to_sim(u, v, .003) for u, v in workspace_outline(pose)]
        self.outline.CreatePointsAttr().Set(points)
        self.outline.CreateCurveVertexCountsAttr().Set([len(points)])

    def place_base(self, pose):
        angle = math.radians(pose["yaw_deg"]) / 2
        position = self.np.array(to_sim(*pose["uv_m"]))
        orientation = self.np.array([math.cos(angle), 0, 0, math.sin(angle)])
        self.robot.set_world_pose(position=position, orientation=orientation)
        self.robot.set_default_state(position=position, orientation=orientation)
        self.update_outline(pose)
        for _ in range(8):
            self.tick()

    def move_robot(self, task_id, pose):
        scan = self.scan_body
        if scan is not None and math.dist(from_sim(scan.get_world_pose()[0])[:2], pose["uv_m"]) < .17:
            raise ValueError("底座距离已经导入的物体太近")
        self.place_base(pose)
        self.store.robot_pose = pose
        self.store.publish(task_id, status="SUCCEEDED", phase="DONE", progress=100,
                           message="Franka 底座已同步", **self.snapshot())

    def extract_scan(self, task_id, state, payload):
        start_joints = self.robot.get_joint_positions().copy()
        self.import_scan(task_id, payload, publish_terminal=False)
        self.execute(task_id, state, start_joints)

    def import_scan(self, task_id, payload, publish_terminal=True):
        import json
        from isaacsim.core.prims import SingleRigidPrim
        from isaacsim.core.utils.types import ArticulationAction
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

        from .scan_motion import RetryGrasp, contact_grasp, supported_hull

        np = self.np
        uv = payload["center_uv_m"]
        if math.dist(uv, self.store.robot_pose["uv_m"]) < .17:
            raise ValueError("物体太靠近机械臂底座")
        self.store.publish(task_id, status="RUNNING", phase="IMPORT", progress=20, message="生成 USD 刚体")
        points = np.asarray(payload["vertices"])
        collider, collider_faces, mass_center = supported_hull(points)
        description = {key: payload[key] for key in ("label", "dimensions_m", "center_uv_m", "color")}
        if "reconstruction" in payload:
            description["reconstruction"] = payload["reconstruction"]
        try:
            width, yaw, grasp_point = contact_grasp(collider, self.store.robot_pose["yaw_deg"], mass_center=mass_center)
            description.update({"grasp_width_m": round(width, 5), "grasp_yaw_rad": yaw,
                                "grasp_point_uvw_m": grasp_point.round(5).tolist()})
        except RetryGrasp:
            pass
        description["model_id"] = task_id
        path = "/World/Scan_" + task_id.replace("-", "_")
        joints = self.robot.get_joint_positions().copy()
        if self.drop:
            self.drop.retain_visual()
        # Deleting a simulated body invalidates PhysX tensor views. Stop before
        # editing the stage and let World rebuild every view after the edit.
        self.world.stop()
        root = UsdGeom.Xform.Define(self.stage, path)
        basis = np.asarray(self.work_basis)

        def mesh_at(name, vertices, faces):
            mesh = UsdGeom.Mesh.Define(self.stage, path + "/" + name)
            mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in vertices @ basis.T])
            mesh.CreateFaceVertexCountsAttr([3] * len(faces))
            mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
            mesh.CreateSubdivisionSchemeAttr("none")
            return mesh

        visual = mesh_at("Visual", points, payload["faces"])
        visual.CreateDisplayColorAttr([Gf.Vec3f(*payload["color"])])
        collision = mesh_at("Collision", collider, collider_faces.tolist())
        collision.CreatePurposeAttr("guide")
        center = np.asarray(to_sim(*uv, -points[:, 2].min() + .001))
        root.AddTranslateOp().Set(Gf.Vec3d(*center))
        prim = root.GetPrim()
        collider_prim = collision.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        grip_joint = UsdPhysics.FixedJoint.Define(self.stage, path + "/GripSupport")
        grip_joint.CreateBody0Rel().SetTargets(["/World/Franka/panda_hand"])
        grip_joint.CreateBody1Rel().SetTargets([path])
        grip_joint.CreateExcludeFromArticulationAttr(True)
        grip_joint.CreateCollisionEnabledAttr(True)
        grip_joint.CreateBreakForceAttr(24.)
        grip_joint.CreateBreakTorqueAttr(.35)
        grip_joint.CreateJointEnabledAttr(False)
        UsdPhysics.CollisionAPI.Apply(collider_prim)
        UsdPhysics.MeshCollisionAPI.Apply(collider_prim).CreateApproximationAttr("convexHull")
        contact = PhysxSchema.PhysxCollisionAPI.Apply(collider_prim)
        contact.CreateContactOffsetAttr(.002)
        contact.CreateRestOffsetAttr(0.)
        contact.CreateTorsionalPatchRadiusAttr(.010)
        contact.CreateMinTorsionalPatchRadiusAttr(.006)
        rigid_properties = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rigid_properties.CreateAngularDampingAttr(1.8)
        rigid_properties.CreateMaxDepenetrationVelocityAttr(.35)
        rigid_properties.CreateSolverPositionIterationCountAttr(16)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(.075)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*(basis @ mass_center)))
        material = UsdShade.Material.Define(self.stage, "/World/ScannedObjectPhysics")
        material_api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        material_api.CreateStaticFrictionAttr(1.25)
        material_api.CreateDynamicFrictionAttr(1.10)
        PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("max")
        UsdShade.MaterialBindingAPI.Apply(collider_prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
        rigid = SingleRigidPrim(path, name="scan_object")
        rigid.set_default_state(position=center, orientation=np.array([1, 0, 0, 0]))
        if (old := self.scan_body) is not None:
            previous = old.prim_path
            self.world.scene.remove_object(old.name, registry_only=True)
            self.stage.RemovePrim(previous)
        self.world.scene.add(rigid)
        self.scan_body = rigid
        self.scan_collider = collider
        self.scan_mass_center = mass_center
        self.grip_joint = grip_joint
        self.world.reset()
        self.robot.set_joint_positions(joints)
        self.robot.apply_action(ArticulationAction(joint_positions=joints))
        self.store.scan = description
        self.store.scan_mesh = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        (self.args.output / "scanned_mesh.json").write_bytes(self.store.scan_mesh)
        self.stage.GetRootLayer().Export(str((self.args.output / "embodied_ar_scan.usd").resolve()))
        for _ in range(20):
            self.tick()
        if publish_terminal:
            self.store.publish(task_id, status="SUCCEEDED", phase="DONE", progress=100,
                               message="扫描网格已导入 Isaac Sim", **self.snapshot())

    def open_gripper(self):
        self.robot.gripper.set_joint_positions(self.robot.gripper.joint_opened_positions)
        self.robot.apply_action(self.robot.gripper.forward(action="open"))

    def execute(self, task_id, state, start_joints=None):
        np = self.np
        body = self.scan_body
        start = body.get_world_pose()[0].copy()
        if self.drop and self.store.scan["model_id"] == self.drop.model_id:
            start = self.drop.source[0].copy()
        target = np.array(state["target_sim_xyz_m"])
        xy = state["target"]["position_xy_m"]
        scan = self.store.scan
        extracting = state["task_type"] == "extract_mesh"
        source = from_sim(start)
        problem = None
        if source[2] < 0 or not on_workbench(source[:2], scan["dimensions_m"]):
            problem = "模型已离开仿真台面。可重置仿真，把它放回导入位置。"
        elif not reachable(source[:2], self.store.robot_pose):
            problem = "模型超出当前机械臂底座的可达范围。请调整底座位置或朝向。"
        elif not reachable(xy, self.store.robot_pose):
            problem = "该落点超出当前机械臂底座的可达范围。请选择更靠近底座的点。"
        if problem:
            self.store.publish(task_id, status="FAILED", phase="VALIDATING", progress=0, message=problem, **self.snapshot())
            return

        self.store.publish(task_id, status="RUNNING", phase="PLANNING", progress=3,
                           message="Franka 前往实物位置" if extracting else "准备 Franka 抓取放置", **self.snapshot())
        self.target.set_world_pose(position=np.array(to_sim(*xy, .001)))
        self.target.set_visibility(True)
        from .scan_motion import run_scan_motion

        result = run_scan_motion(self, task_id, state, body, start, target, start_joints)
        if result is not None:
            success = (result["position_error_m"] <= CONFIG["success_tolerance_m"] and
                       result["placement_height_error_m"] <= .018)
            message = "虚拟模型已提取并放置" if extracting else "抓取放置成功"
            self.store.publish(task_id, status="SUCCEEDED" if success else "FAILED",
                               phase="DONE" if success else "VERIFY", progress=100,
                               message=message if success else "模型未稳定落到指定位置", result=result,
                               **self.snapshot())
