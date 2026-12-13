"""Prepare 4 Hz front-camera sequences directly from public NuPlan DBs and RGB blobs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import pickle

import numpy as np
from PIL import Image
from pyquaternion import Quaternion
from tqdm import tqdm

from camera import center_crop_image, resize_image, undistort_image


CAMERA = "CAM_F0"
CHANNELS = ["CAM_F0", "CAM_L0", "CAM_R0", "CAM_L1", "CAM_R1", "CAM_L2", "CAM_R2", "CAM_B0"]


def prepare_log(job, args):
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
    from nuplan.database.nuplan_db.nuplan_scenario_queries import get_cameras, get_images_from_lidar_tokens
    from nuplan.database.nuplan_db_orm.nuplandb import NuPlanDB
    from driving_command import get_driving_command

    number, path = job
    db = NuPlanDB(str(args.sensor_root), str(path), None)
    records = db.lidar_pc  # Database keyframes provide sensor timestamps and ego poses.
    map_api = get_maps_api(str(args.maps_root), args.map_version, db.log.map_version)
    channels = [CAMERA] if args.front_only_alignment else CHANNELS

    def images(record, cameras):
        return list(get_images_from_lidar_tokens(str(path), [record.token], cameras))

    start = next((i for i, record in enumerate(records) if len(images(record, channels)) == len(channels)), None)
    if start is None or start + 1 >= len(records):
        raise ValueError(f"Could not align camera timestamps in {path.name}")
    # Choose the closer of the adjacent LiDAR timestamp rows, matching the original sample phase.
    def time_error(index):
        candidates = images(records[index], [CAMERA])
        return abs(candidates[0].timestamp - records[index].timestamp) if candidates else float("inf")

    start = min((start + 1, start), key=time_error)
    calibration = {c.token: c for c in get_cameras(str(path), [CAMERA])}
    segments, segment = [], []
    for record in records[start::args.sample_interval]:
        frames = images(record, [CAMERA])
        image_path = args.sensor_root / frames[0].filename_jpg if frames else None
        if segment and (not image_path or not image_path.is_file()
                        or record.scene_token != segment[-1][0].scene_token
                        or abs(record.timestamp - segment[-1][0].timestamp - 250_000) > 50_000):
            segments.append(segment)
            segment = []
        if image_path and image_path.is_file():
            segment.append((record, frames[0], image_path))
    if segment:
        segments.append(segment)
    counts = {}
    prepared = 0
    for segment in segments:
        if len(segment) < args.min_frames:
            continue
        first = segment[0][0]
        counts[first.scene.name] = counts.get(first.scene.name, 0) + 1
        name = f"log-{number:04d}-{first.scene.name}-seq-{counts[first.scene.name]:04d}"
        out = args.output / args.split / name
        folder = out / "images" / CAMERA
        folder.mkdir(parents=True, exist_ok=True)
        route = [token for token in str(first.scene.roadblock_ids).split() if token]
        fields = {key: [] for key in ("timestamps", "frame_tokens", "images", "intrinsics", "extrinsics",
                                     "ego2globals", "driving_commands", "ego_dynamic_states")}
        for index, (record, frame, image_path) in enumerate(segment):
            camera = calibration[frame.camera_token]
            intrinsics = np.array(pickle.loads(camera.intrinsic), dtype=np.float64)
            distortion = np.array(pickle.loads(camera.distortion))
            camera_to_ego = Quaternion(pickle.loads(camera.rotation)).transformation_matrix
            camera_to_ego[:3, 3] = pickle.loads(camera.translation)
            pose = record.ego_pose
            ego_to_world = pose.trans_matrix
            with Image.open(image_path) as source:
                image = np.asarray(source.convert("RGB"))
            original_height, original_width = image.shape[:2]
            if not args.keep_distortion:
                image, intrinsics = undistort_image(image, intrinsics, distortion)
            if not args.keep_original_crop:
                image, intrinsics = center_crop_image(image, intrinsics, *image.shape[:2])
            if args.resize_scale != 1:
                image, intrinsics = resize_image(image, intrinsics, *image.shape[:2],
                                                  round(original_height * args.resize_scale),
                                                  round(original_width * args.resize_scale))
            filename = f"{index:06d}.png"
            Image.fromarray(image).save(folder / filename)
            ego = StateSE2(pose.x, pose.y, pose.quaternion.yaw_pitch_roll[0])
            fields["timestamps"].append(int(record.timestamp))
            fields["frame_tokens"].append(record.token)
            fields["images"].append({CAMERA: f"{CAMERA}/{filename}"})
            fields["intrinsics"].append({CAMERA: intrinsics})
            fields["extrinsics"].append({CAMERA: np.linalg.inv(ego_to_world @ camera_to_ego)})
            fields["ego2globals"].append(ego_to_world)
            fields["driving_commands"].append(get_driving_command(ego, map_api, route))
            fields["ego_dynamic_states"].append([pose.vx, pose.vy, pose.acceleration_x, pose.acceleration_y])
        height, width = image.shape[:2]
        fields.update(sequence_name=name, sequence_length=len(segment), scene_token=first.scene_token,
                      map_location=db.log.map_version, vehicle_name=db.log.vehicle_name,
                      roadblock_ids=route, height=height, width=width)
        temporary = out / "metadata.partial"
        with temporary.open("wb") as handle:
            pickle.dump(fields, handle, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(out / "metadata.pkl")
        prepared += 1
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True, help="Directory of raw NuPlan .db files")
    parser.add_argument("--sensor-root", type=Path, required=True)
    parser.add_argument("--maps-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--map-version", default="nuplan-maps-v1.0")
    parser.add_argument("--sample-interval", type=int, default=5, help="Stride of the 20 Hz NuPlan DB rows")
    parser.add_argument("--min-frames", type=int, default=32)
    parser.add_argument("--resize-scale", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--front-only-alignment", action="store_true", help="Use only CAM_F0 DB rows to determine sampling phase")
    parser.add_argument("--keep-distortion", action="store_true")
    parser.add_argument("--keep-original-crop", action="store_true")
    args = parser.parse_args()
    logs = sorted(args.logs.glob("*.db"))
    if not logs:
        parser.error(f"No .db files in {args.logs}")
    if min(args.workers, args.sample_interval, args.min_frames) < 1 or args.resize_scale <= 0:
        parser.error("worker count, interval, minimum length and resize scale must be positive")
    process = partial(prepare_log, args=args)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        total = sum(tqdm(pool.map(process, enumerate(logs, 1)), total=len(logs), unit="log"))
    if total == 0:
        raise RuntimeError("No camera sequence was written")
    print(f"Prepared {total} sequences in {args.output / args.split}")


if __name__ == "__main__":
    main()
