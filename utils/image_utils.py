# utils/image_utils.py
import numpy as np
from PIL import Image
import cv2
from torchvision import transforms
import pydicom

def load_dicom_slice(dicom_path):
    """加载单个DICOM切片并转换为numpy数组"""
    ds = pydicom.dcmread(dicom_path)
    pixel_array = ds.pixel_array
    # 处理像素值范围
    if pixel_array.dtype != np.float32:
        pixel_array = pixel_array.astype(np.float32)
    return pixel_array

def preprocess_image(image_array, target_size=(256, 256)):
    """预处理图像：归一化、调整大小、转换为PIL Image以便后续ToTensor"""
    # 归一化到 [0, 1]
    if image_array.max() > 1:
        image_array = (image_array - image_array.min()) / (image_array.max() - image_array.min())
    # 转换为PIL Image
    image_pil = Image.fromarray((image_array * 255).astype(np.uint8), mode='L')
    # 调整大小
    image_pil = image_pil.resize(target_size, Image.BILINEAR)
    return image_pil

def calculate_image_sharpness(image_pil):
    """计算图像清晰度 (拉普拉斯方差)"""
    image_np = np.array(image_pil.convert('L'))
    laplacian_var = cv2.Laplacian(image_np, cv2.CV_64F).var()
    return laplacian_var

def calculate_entropy(image_pil):
    """计算图像信息熵"""
    image_np = np.array(image_pil.convert('L'))
    hist, _ = np.histogram(image_np.flatten(), bins=256, range=[0,256])
    hist = hist[hist > 0]  # Remove zero counts
    prob = hist / hist.sum()
    entropy = -np.sum(prob * np.log2(prob))
    return entropy

# 定义Transform
transform_to_tensor = transforms.Compose([
    transforms.ToTensor(),
    # transforms.Normalize(mean=[0.5], std=[0.5]) # 根据你的模型训练时的预处理调整
])