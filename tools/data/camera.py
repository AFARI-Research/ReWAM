import math
import cv2
import numpy as np

def undistort_image(image, camera_matrix, dist_coeffs, alpha=0.0):
    """
    对图像进行去畸变，并返回去畸变后的图像和新的相机内参矩阵。

    参数:
        image: np.ndarray, 输入图像（BGR 或灰度）
        camera_matrix: list or np.ndarray, 原始相机内参 [fx, fy, cx, cy] 或 3x3 矩阵
        dist_coeffs: list or np.ndarray, 畸变系数 [k1, k2, p1, p2, k3]
        alpha: float, 缩放参数 (0~1)
               alpha=0: 裁剪所有无效像素，输出图像无黑边
               alpha=1: 保留所有像素，输出图像可能有黑边
               中间值则折中

    返回:
        undistorted_img: np.ndarray, 去畸变后的图像
        new_camera_matrix: np.ndarray, 新的 3x3 内参矩阵
    """
    # 确保相机内参为 3x3 矩阵
    if isinstance(camera_matrix, (list, tuple)) and len(camera_matrix) == 4:
        fx, fy, cx, cy = camera_matrix
        K = np.array([[fx, 0, cx],
                      [0, fy, cy],
                      [0, 0, 1]], dtype=np.float64)
    else:
        K = np.array(camera_matrix, dtype=np.float64)
        if K.shape != (3, 3):
            raise ValueError("camera_matrix 必须是 4 元素列表或 3x3 矩阵")

    # 畸变系数转换为 OpenCV 格式
    dist_coeffs = np.array(dist_coeffs, dtype=np.float64).flatten()
    # OpenCV 的畸变系数顺序为 (k1, k2, p1, p2, k3, ...)
    # 这里输入已包含 k1,k2,p1,p2,k3，直接使用即可

    h, w = image.shape[:2]
    image_size = (w, h)

    # 获取最优的新相机内参和有效区域 ROI
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(K, dist_coeffs,
                                                            image_size, alpha,
                                                            image_size)

    # 执行去畸变
    undistorted_img = cv2.undistort(image, K, dist_coeffs, None, new_camera_matrix)

    # 可选：根据 ROI 裁剪图像并调整新内参中的主点坐标
    # 如果 alpha=0，ROI 是裁剪区域；alpha=1 时 ROI 通常为 (0,0,w,h)
    x, y, w_roi, h_roi = roi
    if alpha == 0.0:
        undistorted_img = undistorted_img[y:y+h_roi, x:x+w_roi]
        # 调整新内参：主点减去裁剪偏移
        new_camera_matrix[0, 2] -= x
        new_camera_matrix[1, 2] -= y

    return undistorted_img, new_camera_matrix


def center_crop_image(image, intri, height, width):
    cx, cy = intri[0, 2], intri[1, 2]
    if cx <= width / 2.0 and cy <= height / 2.0:
        left = 0
        right = math.floor(2 * cx)
        top = 0
        bottom = math.floor(2 * cy)
        image = image[top:bottom, left:right, :]
    elif cx > width / 2.0 and cy <= height / 2.0:
        left = math.floor(2 * cx - width)
        right = width
        top = 0
        bottom = math.floor(2 * cy)
        image = image[top:bottom, left:right, :]
        intri[0, 2] -= left
    elif cx <= width / 2.0 and cy > height / 2.0:
        left = 0
        right = math.floor(2 * cx)
        top = math.floor(2 * cy - height)
        bottom = height
        image = image[top:bottom, left:right, :]
        intri[1, 2] -= top
    elif cx > width / 2.0 and cy > height / 2.0:
        left = math.floor(2 * cx - width)
        right = width
        top = math.floor(2 * cy - height)
        bottom = height
        image = image[top:bottom, left:right, :]
        intri[0, 2] -= left
        intri[1, 2] -= top
    else:
        print(f"Invalid principle point position: {cx}, {cy}, {width}, {height}")
        raise ValueError("Invalid principle point position")
    return image, intri


def resize_image(image, intri, height, width, new_height, new_width):
    image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
    intri[0] *= new_width / width
    intri[1] *= new_height / height
    return image, intri

