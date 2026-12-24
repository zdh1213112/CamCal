"""Generate Gazebo Fortress assets with a generic rig or a local EGO-4B URDF."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from camcal.fixture import OFFSETS, charuco
from ego_calibration import ROOT
from ego_calibration.camera import STREAMS, load_cameras
from ego_calibration.demo import demo_cameras

GZ = ROOT / "gazebo"
ASSET = GZ / "assets"
OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])
BOARD_NAMES = ["center", "left", "right", "top", "bottom"]
S = ET.SubElement


def transform(R=None, p=(0, 0, 0)):
    if R is None:
        R = np.eye(3)
    return np.vstack([np.c_[R, p], [0, 0, 0, 1]])


def xyz(v):
    return " ".join(f"{x:.14g}" for x in v)


def pose(T):
    return xyz([*T[:3, 3], *Rotation.from_matrix(T[:3, :3]).as_euler("xyz")])


def urdf_origin(element):
    node = element.find("origin")
    if node is None:
        return np.eye(4)
    return transform(
        Rotation.from_euler("xyz", np.fromstring(node.get("rpy"), sep=" ")).as_matrix(),
        np.fromstring(node.get("xyz"), sep=" "),
    )


def save(tree, path):
    ET.indent(tree)
    ET.ElementTree(tree).write(path, encoding="utf-8", xml_declaration=True)


def visual(link, name, T, color, size=None, mesh=None, collision=False):
    v = S(link, "visual", name=name)
    S(v, "pose").text = pose(T)
    geom = S(v, "geometry")
    if mesh:
        S(S(geom, "mesh"), "uri").text = mesh.absolute().as_uri()
    else:
        S(S(geom, "box"), "size").text = xyz(size)
    # Leave textured OBJ materials intact in the interactive Ogre scene.
    if color is not None:
        mat = S(v, "material")
        for key in ["diffuse", "ambient"]:
            S(mat, key).text = xyz([*color, 1])
    if collision:
        body = S(link, "collision", name=name + "_collision")
        S(body, "pose").text = pose(T)
        S(S(S(body, "geometry"), "box"), "size").text = xyz(size)


def make_board(name, offset):
    folder = ASSET / name
    folder.mkdir(exist_ok=True, parents=True)
    im = np.pad(charuco(offset).generateImage((2800, 2800), marginSize=0), 70, constant_values=255)
    if not cv2.imwrite(str(folder / "face.png"), im):
        raise OSError("texture")
    (folder / "face.mtl").write_text(
        "newmtl paper\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd face.png\n"
    )
    (folder / "face.obj").write_text("""mtllib face.mtl
o ChArUco
v -0.21 -0.21 0
v 0.21 -0.21 0
v 0.21 0.21 0
v -0.21 0.21 0
vt 0 1
vt 1 1
vt 1 0
vt 0 0
vn 0 0 -1
usemtl paper
f 1/1/1 3/3/1 2/2/1
f 1/1/1 4/4/1 3/3/1
""")
    sdf = ET.Element("sdf", version="1.9")
    model = S(sdf, "model", name="panel_" + name)
    S(model, "static").text = "true"
    link = S(model, "link", name="panel")
    visual(link, "print_" + name, np.eye(4), None, mesh=folder / "face.obj")
    visual(
        link,
        "substrate",
        transform(p=(0, 0, 0.0031)),
        (0.13, 0.19, 0.23),
        (0.42, 0.42, 0.006),
        collision=True,
    )
    save(sdf, folder / "model.sdf")
    (folder / "model.config").write_text(
        f'<model><name>panel_{name}</name><version>1.0</version><sdf version="1.9">model.sdf</sdf><author><name>EGO</name></author><description>420 mm ChArUco IDs {offset}-{offset + 49}</description></model>\n'
    )


def trajectory(base_to_optical, check, count):
    # Smooth 6-DOF motion of the entire head, not five moving targets.
    path = []
    for j in range(count):
        t = j * 2 * np.pi / count
        phase = 1.3 if check else 0
        ang = np.array(
            [0.145 * np.sin(2 * t + phase), 0.18 * np.sin(t + phase), 0.17 * np.sin(3 * t - phase)]
        )
        delta = np.array(
            [
                0.053 * np.sin(t * 3 + phase),
                0.052 * np.sin(t * 2 - phase),
                0.060 * np.sin(t - phase),
            ]
        )
        if check:
            ang = ang[[1, 2, 0]] * 0.86
            delta = delta[[2, 0, 1]] * 0.91 + [0, 0, 0.025]
        R = OPTICAL @ Rotation.from_rotvec(ang).as_matrix()
        optical = transform(R, np.array([0, 0, 1.20]) + OPTICAL @ delta - R[:, 0] * 0.05)
        path.append(pose(optical @ np.linalg.inv(base_to_optical)))
    return "\n".join(path) + "\n"


def hardware(urdf_path, calibration):
    urdf = ET.parse(urdf_path)
    origins = {"base_link": np.eye(4)}
    for joint in urdf.findall("joint"):
        if joint.get("type") != "fixed" or joint.find("parent").get("link") != "base_link":
            raise ValueError("Expected fixed tn2610 joints relative to base_link")
        origins[joint.find("child").get("link")] = urdf_origin(joint)
    link = ASSET / "tn2610"
    package = urdf_path.parent.parent
    if link.is_symlink() and link.resolve() != package:
        link.unlink()
    if not link.is_symlink():
        link.symlink_to(package, target_is_directory=True)
    cams = load_cameras(yaml.safe_load(calibration.read_text()))
    truth = []
    for key in STREAMS:
        cam = cams[key]
        truth.append(
            {
                "size": [cam.width, cam.height],
                "kb": [cam.K[0, 0], cam.K[1, 1], *cam.K[:2, 2], *cam.D],
                "T": transform(cam.R, cam.t).tolist(),
            }
        )
    return urdf, origins, truth


def add_hardware_visuals(base, urdf, origins):
    for link in urdf.findall("link"):
        name = link.get("name")
        for vis in link.findall("visual"):
            path = ASSET / "tn2610" / vis.find("geometry/mesh").get("filename").split("tn2610/")[-1]
            if not path.is_file():
                raise FileNotFoundError(path)
            color = (
                (0.12, 0.18, 0.22)
                if name.startswith("camera")
                else ((0.1, 0.56, 0.43) if name.startswith("imu") else (0.69, 0.76, 0.83))
            )
            visual(base, name, origins[name] @ urdf_origin(vis), color, mesh=path)


def build(urdf_path=None, calibration=None):
    ASSET.mkdir(exist_ok=True, parents=True)
    if (urdf_path is None) != (calibration is None):
        raise ValueError("Provide both a URDF and a camera calibration")
    if urdf_path:
        urdf, origins, truth = hardware(urdf_path, calibration)
        base0 = origins["camera0_link"]
        model = "tn2610"
    else:
        truth = demo_cameras()
        base0 = transform(OPTICAL, (0, 0.05, 0))
        model = "demo_rig"
    root = ET.Element("sdf", {"version": "1.9", "xmlns:ignition": "http://gazebosim.org/schema"})
    world = S(root, "world", name="ego_lab")
    physics = S(world, "physics", name="step", type="ignored")
    S(physics, "max_step_size").text = "0.05"
    S(physics, "real_time_factor").text = "1"
    for plugin, label in [
        ("physics", "Physics"),
        ("user-commands", "UserCommands"),
        ("scene-broadcaster", "SceneBroadcaster"),
    ]:
        S(
            world,
            "plugin",
            filename="ignition-gazebo-" + plugin + "-system",
            name="ignition::gazebo::systems::" + label,
        )
    plugin = S(world, "plugin", filename="libego_kb4.so", name="EgoKB4")
    S(plugin, "head_model").text = model
    S(plugin, "intrinsics").text = str(ASSET / "lenses.txt")
    S(plugin, "trajectory").text = str(ASSET / "demo.txt")
    scene = S(world, "scene")
    S(scene, "ambient").text = ".85 .85 .85 1"
    S(scene, "background").text = ".78 .83 .88 1"
    S(scene, "grid").text = "false"
    light = S(world, "light", type="directional", name="softbox")
    S(light, "direction").text = "1 1 -1"
    S(light, "diffuse").text = ".55 .55 .55 1"
    S(light, "cast_shadows").text = "false"
    # Use Gazebo's standard controls with an initial view centred on the working volume.
    gui = ET.parse("/usr/share/ignition/ignition-gazebo6/worlds/camera_sensor.sdf").find(
        "world/gui"
    )
    for child in list(gui):
        if child.get("filename") in ("ImageDisplay", "TopicEcho", "TopicViewer"):
            gui.remove(child)
    gui.find(".//camera_pose").text = "-1.42 -0.47 1.63 0 0.24 0.28"
    minimal = ET.parse("/usr/share/ignition/ignition-gazebo6/worlds/minimal_scene.sdf").find(
        "world/gui"
    )
    for name in ("SelectEntities", "TransformControl", "Screenshot"):
        control = minimal.find(f'plugin[@filename="{name}"]')
        if name == "SelectEntities":
            control.find("ignition-gui/anchors").set("target", "3D View")
        gui.append(control)
    world.append(gui)
    stand = S(world, "model", name="fixture_support")
    S(stand, "static").text = "true"
    support = S(stand, "link", name="stand")
    for name, pos, size in [
        ("column", (0.455, 0, 0.78), (0.032, 0.032, 1.52)),
        ("base", (0.28, 0, 0.021), (0.50, 0.74, 0.042)),
        ("cross", (0.438, 0, 1.20), (0.026, 0.62, 0.026)),
        ("upright", (0.435, 0, 1.20), (0.025, 0.026, 0.62)),
    ]:
        visual(support, name, transform(p=pos), (0.16, 0.23, 0.28), size)
    for j, (axis, sign) in enumerate([(0, 0), (0, -1), (0, 1), (1, -1), (1, 1)]):
        name = BOARD_NAMES[j]
        make_board(name, OFFSETS[j])
        R = Rotation.from_euler("yx"[axis], 65 * sign * (1 - 2 * axis), degrees=True).as_matrix()
        d = np.eye(3)[axis] * sign
        center = [0.40, 0, 1.20] + OPTICAL @ (0.220 * d + R @ (0.210 * d))
        inc = S(world, "include")
        S(inc, "uri").text = (ASSET / name / "model.sdf").as_uri()
        S(inc, "pose").text = pose(transform(OPTICAL @ R, center))
    for kind, n in [("train", 36), ("check", 20), ("demo", 200)]:
        (ASSET / (kind + ".txt")).write_text(trajectory(base0, kind == "check", n))
    head = S(world, "model", name=model)
    S(head, "static").text = "true"
    S(head, "pose").text = (ASSET / "train.txt").read_text().splitlines()[0]
    base = S(head, "link", name="base_link")
    if urdf_path:
        add_hardware_visuals(base, urdf, origins)
    else:
        # A simple four-camera frame. The demo needs no vendor meshes or serial numbers.
        visual(
            base, "front", transform(p=(-0.033, 0, 0)), (0.18, 0.26, 0.32), (0.024, 0.186, 0.027)
        )
        for side in (-1, 1):
            visual(
                base,
                f"arm_{side}",
                transform(p=(-0.080, 0.084 * side, 0)),
                (0.32, 0.46, 0.5),
                (0.115, 0.014, 0.022),
            )
    mounts = {}
    for key, spec in zip(STREAMS, truth):
        sensor_pose = base0 @ np.linalg.inv(spec["T"])
        if urdf_path:
            errs = {
                name: np.linalg.norm(sensor_pose[:3, 3] - p[:3, 3])
                for name, p in origins.items()
                if name.startswith("camera")
            }
            link = min(errs, key=errs.get)
            dr = np.rad2deg(
                Rotation.from_matrix(origins[link][:3, :3].T @ sensor_pose[:3, :3]).magnitude()
            )
            if errs[link] > 0.005 or dr > 4 or link in [v["mesh"] for v in mounts.values()]:
                raise ValueError(f"Check housing fit for {key} {link}: {errs[link]}, {dr}")
            mounts[key] = {"mesh": link, "delta_mm": 1000 * errs[link], "delta_deg": dr}
        else:
            visual(
                base,
                key + "_housing",
                sensor_pose @ transform(p=(0, 0, -0.012)),
                (0.1, 0.16, 0.22),
                (0.018, 0.018, 0.024),
            )
            visual(base, key + "_lens", sensor_pose, (0.02, 0.05, 0.05), (0.011, 0.011, 0.002))
        s = S(base, "sensor", {"name": key, "type": "custom", "ignition:type": "kb4"})
        S(s, "pose").text = pose(sensor_pose)
        S(s, "topic").text = "/ego/" + key + "/image"
        S(s, "always_on").text = "true"
    (ASSET / "lenses.txt").write_text("".join(xyz(cam["size"] + cam["kb"]) + "\n" for cam in truth))
    (ASSET / "rig.json").write_text(
        json.dumps(
            {
                "model": model,
                "source": str(calibration) if calibration else "synthetic",
                "urdf": str(urdf_path) if urdf_path else None,
                "mapping": mounts,
                "truth": truth,
            },
            indent=2,
        )
    )
    save(root, GZ / "ego_charuco.sdf")
    print("Gazebo model", model, GZ / "ego_charuco.sdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo", action="store_true", help="Use the public synthetic rig even if local.json exists"
    )
    parser.add_argument("--urdf", type=Path, help="tn2610/urdf/tn2610.urdf")
    parser.add_argument("--calibration", type=Path, help="EGOViewer camera YAML")
    args = parser.parse_args()
    local = GZ / "local.json"
    if args.demo and (args.urdf or args.calibration):
        parser.error("Choose --demo or provide both local files")
    if not args.demo and not (args.urdf or args.calibration) and local.is_file():
        spec = json.loads(local.read_text())
        args.urdf = Path(spec["urdf"])
        args.calibration = Path(spec["calibration"])
    if bool(args.urdf) != bool(args.calibration):
        parser.error("--urdf and --calibration are required together")
    if args.urdf:
        build(
            args.urdf.expanduser().resolve(strict=True),
            args.calibration.expanduser().resolve(strict=True),
        )
    else:
        build()


if __name__ == "__main__":
    main()
