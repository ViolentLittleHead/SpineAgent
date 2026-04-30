import requests
import json
import os

class ZhipuAPITool:
    """
    封装智谱AI API调用的工具类
    """
    def __init__(self, api_key_env_name="ZHIPU_API_KEY"):
        """
        初始化API工具
        :param api_key_env_name: 存储API密钥的环境变量名
        """
        self.api_key = os.getenv(api_key_env_name)
        if not self.api_key:
            raise ValueError(f"Environment variable '{api_key_env_name}' not set.")
        
        self.url = "https://open.bigmodel.cn/api/paas/v4/chat/completions" # 智谱AI API示例URL
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

    def generate_report(self, analysis_results):
        """
        调用LLM生成自然语言诊断报告
        :param analysis_results: 包含诊断结果的字典
        :return: LLM生成的报告文本
        """
        prompt = self._create_report_prompt(analysis_results)
        
        payload = {
            "model": "glm-4", # 或其他你选择的智谱模型
            "messages": [
                {"role": "system", "content": "你是一位专业的放射科医生，擅长解读腰椎MRI影像。请根据提供的影像分析结果，生成一份简洁、专业、易于理解的诊断报告。"},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.1, # 降低随机性，使报告更稳定
        }

        response = requests.post(self.url, headers=self.headers, data=json.dumps(payload))
        
        if response.status_code == 200:
            result = response.json()
            report_text = result['choices'][0]['message']['content'].strip()
            return report_text
        else:
            print(f"❌ Zhipu API Error: {response.status_code}, {response.text}")
            return f"API调用失败: {response.text}"

    def _create_report_prompt(self, results):
        """
        构建发送给LLM的提示词
        """
        prompt = f"""
        请基于以下MRI影像分析结果，撰写一份诊断报告：

        - 最佳切片文件名: {results.get('best_slice_name', 'N/A')}
        - 切片质量评分: {results.get('slice_quality_score', 'N/A'):.2f}
        - 椎间盘分割Dice系数: {results.get('dice_score', 'N/A'):.3f}
        - 诊断类别: {results.get('pathology', 'N/A')}
        - 详细位置: L4/L5, L5/S1 (或其他根据结果动态确定的位置)

        请报告应包含：
        1. 概述本次检查的主要发现。
        2. 对诊断类别的解释（如“突出”、“膨出”）。
        3. 对病变严重程度的初步评估。
        4. 建议的后续步骤或随访周期。
        """
        return prompt

    def decide_next_action(self, current_results, context_info=None):
        """
        （可选功能）调用LLM决定下一步行动
        :param current_results: 当前诊断结果
        :param context_info: 额外的上下文信息（如病史）
        :return: 下一步行动的建议（如“继续检查L5/S1”, “生成报告”, “请求人工审核”）
        """
        # 这个功能可以根据具体需求扩展
        # 示例提示词
        decision_prompt = f"""
        当前诊断结果: {json.dumps(current_results, indent=2)}
        上下文信息: {context_info or '无'}
        
        基于以上信息，请推荐下一步的最佳行动。
        选项: ['继续检查', '生成报告', '请求审核']
        """
        
        payload = {
            "model": "glm-4",
            "messages": [
                {"role": "system", "content": "你是一个医疗决策助手，负责根据诊断结果推荐下一步行动。"},
                {"role": "user", "content": decision_prompt}
            ],
            "temperature": 0.0, # 决策需要确定性
        }
        
        response = requests.post(self.url, headers=self.headers, data=json.dumps(payload))
        
        if response.status_code == 200:
            result = response.json()
            action = result['choices'][0]['message']['content'].strip()
            return action
        else:
            print(f"❌ Zhipu API Decision Error: {response.status_code}, {response.text}")
            return "请求审核" # 默认动作


# --- 用于测试 ---
if __name__ == "__main__":
    # 需要先设置环境变量 export ZHIPU_API_KEY='your_zhipu_api_key_here'
    api_tool = ZhipuAPITool()
    
    mock_results = {
        "best_slice_name": "img_105.dcm",
        "slice_quality_score": 0.92,
        "dice_score": 0.88,
        "pathology": "突出"
    }
    
    report = api_tool.generate_report(mock_results)
    print("--- Generated Report ---")
    print(report)
    print("--- End Report ---")
    
    action = api_tool.decide_next_action(mock_results)
    print(f"Recommended Action: {action}")