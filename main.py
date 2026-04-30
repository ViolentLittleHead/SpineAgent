import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agents.slice_selector_agent import SliceSelectorAgent
from tools.spine_diagnosis_tool import SpineDiagnosisTool
from tools.zhipu_api_tool import ZhipuAPITool # 导入新工具
import numpy as np
import matplotlib.pyplot as plt

def run_spine_agent_workflow(dicom_folder, model_path):
    print("🚀 启动 SpineAgent 诊断工作流...")

    # 1. 初始化所有组件
    print("\n--- 初始化组件 ---")
    diagnosis_tool = SpineDiagnosisTool(model_path=model_path)
    selector_agent = SliceSelectorAgent(dicom_folder)
    zhipu_tool = ZhipuAPITool() # 初始化API工具

    # 2. 筛选阶段
    print("\n--- 执行切片筛选 ---")
    best_candidate_list = selector_agent.select_best_slice(num_candidates=3)
    best_slice_score, best_slice_path = best_candidate_list[0]

    # 3. 诊断阶段 (调用你的自研模型)
    print("\n--- 执行诊断 ---")
    print(f"   正在使用切片: {os.path.basename(best_slice_path)}")
    result = diagnosis_tool.infer(best_slice_path)

    # 4. 决策与报告
    print("\n--- 生成诊断报告 ---")
    final_status = ""
    if result['status'] == 'success':
        print(f"   ✅ 本地模型诊断完成!")
        print(f"   - 使用切片: {os.path.basename(best_slice_path)} (评分: {best_slice_score:.2f})")
        print(f"   - 分割质量 (Dice): {result['dice']:.3f}")
        print(f"   - 诊断结果: {result['pathology']}")

        # --- 调用Zhipu API生成报告 ---
        print("\n--- 调用Zhipu API生成报告 ---")
        analysis_summary = {
            "best_slice_name": os.path.basename(best_slice_path),
            "slice_quality_score": best_slice_score,
            "dice_score": result['dice'],
            "pathology": result['pathology']
        }
        
        zhipu_report = zhipu_tool.generate_report(analysis_summary)
        print("--- Zhipu AI 生成的诊断报告 ---")
        print(zhipu_report)
        print("--------------------------------")
        
        # --- 可选：调用Zhipu API决定下一步行动 ---
        # action_suggestion = zhipu_tool.decide_next_action(analysis_summary)
        # print(f"AI建议下一步: {action_suggestion}")
        
        # 可选：可视化结果
        visualize_result(best_slice_path, result.get('pred_mask', None))
        
        final_status = "诊断完成 (含AI报告)"
    else:
        print(f"   ⚠️ 警告: 本地模型诊断失败 - {result['reason']}")
        # 尝试备选切片的逻辑保持不变...
        for i in range(1, len(best_candidate_list)):
            _, next_best_slice_path = best_candidate_list[i]
            print(f"      尝试切片 {os.path.basename(next_best_slice_path)}...")
            next_result = diagnosis_tool.infer(next_best_slice_path)
            if next_result['status'] == 'success':
                 print(f"      ✅ 备选切片诊断成功!")
                 print(f"      - 使用切片: {os.path.basename(next_best_slice_path)}")
                 print(f"      - 分割质量 (Dice): {next_result['dice']:.3f}")
                 print(f"      - 诊断结果: {next_result['pathology']}")
                 
                 # --- 为备选结果也生成AI报告 ---
                 analysis_summary = {
                    "best_slice_name": os.path.basename(next_best_slice_path),
                    "slice_quality_score": selector_agent.evaluate_image_quality(next_best_slice_path),
                    "dice_score": next_result['dice'],
                    "pathology": next_result['pathology']
                }
                 zhipu_report = zhipu_tool.generate_report(analysis_summary)
                 print("--- Zhipu AI 生成的备选诊断报告 ---")
                 print(zhipu_report)
                 print("--------------------------------")
                 
                 visualize_result(next_best_slice_path, next_result.get('pred_mask', None))
                 final_status = "诊断完成 (备选, 含AI报告)"
                 break
            else:
                print(f"      ❌ 备选切片失败: {next_result.get('reason', 'Unknown error')}")
        
        if not final_status.startswith("诊断完成"):
            print("   ❌ 所有候选切片均未能通过诊断，需人工介入。")
            final_status = "诊断失败"
    
    return final_status, result

def visualize_result(image_path, pred_mask):
    """可视化原始图像和预测掩膜"""
    if pred_mask is not None:
        from utils.image_utils import load_dicom_slice, preprocess_image
        image_array = load_dicom_slice(image_path)
        image_pil = preprocess_image(image_array, target_size=(256, 256))
        image_np = np.array(image_pil)
        
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        ax[0].imshow(image_np, cmap='gray')
        ax[0].set_title('Original Image')
        ax[0].axis('off')

        ax[1].imshow(image_np, cmap='gray')
        ax[1].contour(pred_mask, levels=[0.5], colors='red', linewidths=1)
        ax[1].set_title('Prediction Mask Overlay')
        ax[1].axis('off')
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    DICOM_FOLDER_PATH = "./data/dicom_patient_001/"
    MODEL_PATH = "./models/SuZhou/weights20250530_09_39_29.pt"
    
    # 设置你的智谱API Key (在运行前确保已设置环境变量)
    # export ZHIPU_API_KEY='your_actual_zhipu_key_here'
    if not os.getenv("ZHIPU_API_KEY"):
        print("❌ 错误: 未找到 ZHIPU_API_KEY 环境变量。请设置后再运行。")
        exit()
    
    if not os.path.exists(DICOM_FOLDER_PATH):
        print(f"❌ 错误: DICOM文件夹不存在: {DICOM_FOLDER_PATH}")
        exit()
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 错误: 模型文件不存在: {MODEL_PATH}")
        exit()

    status, details = run_spine_agent_workflow(DICOM_FOLDER_PATH, MODEL_PATH)
    print(f"\n最终状态: {status}")