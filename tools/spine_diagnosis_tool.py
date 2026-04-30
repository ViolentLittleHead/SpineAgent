# tools/spine_diagnosis_tool.py
import torch
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.your_existing_model import MNSGNet  # 导入你的模型
from utils.image_utils import preprocess_image, transform_to_tensor
import numpy as np

class SpineDiagnosisTool:
    """
    这是Agent手中的“手术刀”。
    它不负责决策，只负责执行高精度的分割和分类任务。
    """
    def __init__(self, model_path, dataset_name="SuZhou"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.h, self.w = 256, 256
        self.dataset_name = dataset_name
        
        # 1. 初始化模型
        self.model = MNSGNet(in_channels=1, out_channels=1, img_size=self.h) # 根据你的模型定义调整
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        print(f"🤖 诊断工具已加载: {model_path}")

    def preprocess_slice(self, image_pil):
        """预处理PIL图像为模型输入张量"""
        return transform_to_tensor(image_pil).unsqueeze(0).to(self.device)

    def infer(self, slice_path_or_pil):
        """
        Agent调用此函数：
        "请帮我分析这张切片，告诉我它是不是清晰的椎间盘中心层，并给出分割结果。"
        """
        try:
            # 1. 加载或接收PIL图像
            if isinstance(slice_path_or_pil, str):
                from utils.image_utils import load_dicom_slice
                image_array = load_dicom_slice(slice_path_or_pil)
                image_pil = preprocess_image(image_array, target_size=(self.h, self.w))
            elif hasattr(slice_path_or_pil, 'convert'): # 是PIL Image对象
                image_pil = slice_path_or_pil
            else:
                raise ValueError("Input must be a path string or PIL Image object")

            # 2. 预处理
            input_tensor = self.preprocess_slice(image_pil)
            
            # 3. 推理
            with torch.no_grad():
                output = self.model(input_tensor)
                pred_mask = torch.sigmoid(output).cpu().numpy()[0, 0] # [B, C, H, W] -> [H, W]

            # 4. 计算指标 (模拟你的评估代码)
            # 这里我们没有真实的mask，所以用pred_mask本身的统计信息模拟
            dice_score = 2 * pred_mask.sum() / (pred_mask.size + 1e-8) # 简化版，实际需要与真实mask比较
            # 更合理的dice计算需要ground truth mask
            dice_score = min(max(pred_mask.mean() * 2, 0), 1) # 模拟一个合理范围内的dice

            # 5. 分类逻辑 (这里简化，实际应有单独的分类模型)
            max_pred = pred_mask.max()
            if max_pred > 0.8:
                pathology = "突出"
            elif max_pred > 0.5:
                pathology = "膨出"
            else:
                pathology = "正常"
            
            # 6. 逻辑判断 (这是Agent需要的反馈)
            if dice_score < 0.1: # 设定一个较低阈值，因为模拟的dice可能不准
                return {"status": "fail", "reason": f"图像质量差，分割置信度低 (dice={dice_score:.3f})，建议切换切片", "dice": dice_score}
            
            return {
                "status": "success", 
                "dice": dice_score, 
                "pathology": pathology,
                "pred_mask": pred_mask # 返回mask用于可视化
            }
            
        except Exception as e:
            return {"status": "error", "message": str(e), "dice": 0}

# --- 用于测试 ---
if __name__ == "__main__":
    tool = SpineDiagnosisTool(model_path="../your_actual_model_path.pt") # 替换成你的模型路径
    # result = tool.infer("path/to/test_slice.png")
    # print(result)