import torch


def collate_fn(batch: list[dict]) -> dict:
    """
    Args:
        batch (list[dict]): List of dictionaries containing items.

    Returns:
        dict: Dictionary with tensors collated into batches.
    """
    if not batch:
        return {}
    collated_batch = {}
    keys = batch[0].keys()

    if "dataset_name" in keys:
        names = [item["dataset_name"] for item in batch]
        collated_batch["dataset_name"] = names

    if "sequence_name" in keys:
        sequence_names = [item["sequence_name"] for item in batch]
        collated_batch["sequence_name"] = sequence_names

    for metadata_key in (
        "navsim_token",
        "navsim_log_name",
        "mapped_processed_split",
    ):
        if metadata_key in keys:
            collated_batch[metadata_key] = [
                item[metadata_key] for item in batch
            ]
    
    if "scene_token" in keys:
        scene_tokens = [item["scene_token"] for item in batch]
        collated_batch["scene_token"] = scene_tokens
    
    if "frame_indices" in keys:
        frame_indices = [item["frame_indices"] for item in batch]
        collated_batch["frame_indices"] = frame_indices
    
    if "images" in keys:
        collated_batch["images"] = torch.stack([item["images"] for item in batch], dim=0)

    if "actions" in keys:
        collated_batch["actions"] = torch.stack([item["actions"] for item in batch], dim=0)

    if "driving_command" in keys:
        collated_batch["driving_command"] = torch.stack(
            [item["driving_command"] for item in batch], dim=0
        )

    if "ego_status" in keys:
        collated_batch["ego_status"] = torch.stack(
            [item["ego_status"] for item in batch], dim=0
        )

    if "driving_commands" in keys:
        collated_batch["driving_commands"] = torch.stack(
            [item["driving_commands"] for item in batch], dim=0
        )

    if "ego_statuses" in keys:
        collated_batch["ego_statuses"] = torch.stack(
            [item["ego_statuses"] for item in batch], dim=0
        )

    if "ego_poses" in keys:
        collated_batch["ego_poses"] = torch.stack([item["ego_poses"] for item in batch], dim=0)

    if "history_camera_intrinsics" in keys:
        collated_batch["history_camera_intrinsics"] = torch.stack(
            [item["history_camera_intrinsics"] for item in batch], dim=0
        )

    if "history_ego_to_camera" in keys:
        collated_batch["history_ego_to_camera"] = torch.stack(
            [item["history_ego_to_camera"] for item in batch], dim=0
        )

    if "frames" in keys:
        multi_subsequence_idxs = []
        multi_camera_names = []
        multi_images = []
        for item in batch:
            multi_subsequence_idxs_i = []
            multi_camera_names_i = []
            multi_images_i = []
            for frame_item in item["frames"]:
                for camera_item in frame_item["cameras"]:
                    multi_subsequence_idxs_i.append(frame_item["subsequence_idx"])
                    multi_camera_names_i.append(camera_item["camera_name"])
                    multi_images_i.append(camera_item["image"])
            multi_subsequence_idxs.append(multi_subsequence_idxs_i)
            multi_camera_names.append(multi_camera_names_i)
            multi_images.append(torch.stack(multi_images_i, dim=0))
        multi_images = torch.stack(multi_images, dim=0)
        collated_batch["images"] = multi_images
        collated_batch["subsequence_idxs"] = multi_subsequence_idxs
        collated_batch["camera_names"] = multi_camera_names

    return collated_batch
