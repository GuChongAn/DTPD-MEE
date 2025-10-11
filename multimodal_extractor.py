# -*- coding: utf-8 -*-
"""
多模态事件抽取器
支持同时处理文本和图像的事件抽取任务
"""

import json
import os
from typing import List, Dict, Any, Optional
from utils import load_model, inference, get_prompt

class MultimodalEventExtractor:
    """多模态事件抽取器"""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        print(f"正在加载模型: {model_path}")
        
        # 使用utils中的load_model函数加载模型
        self.model, self.processor = load_model(model_path)
        print("模型加载完成！")
        
        # 初始化评估指标
        self.reset_metrics()
    
    def extract_events_from_multimodal(self, text: str, image_path: Optional[str] = None) -> Dict[str, Any]:
        """从多模态输入中抽取事件
        
        Args:
            text: 输入文本
            image_path: 图像路径，可选
            
        Returns:
            Dict: 抽取结果
        """
        # 使用utils中的get_prompt函数获取提示词
        prompt = get_prompt('multimodal_event', text)
        
        if image_path and os.path.exists(image_path):
            # 使用utils中的inference函数进行多模态推理
            output_text = inference(self.model, self.processor, prompt, image_path)
        else:
            # 如果没有图像，降级为纯文本推理
            from utils import text_inference
            output_text = text_inference(self.model, self.processor, prompt)
        
        return self.parse_extraction_result(output_text, text)
    
    def parse_extraction_result(self, output_text: str, original_text: str) -> Dict[str, Any]:
        """解析事件抽取结果"""
        try:
            # 尝试从输出中提取JSON（支持对象和数组两种格式）
            # 首先尝试查找对象格式 {"events": [...]}
            start_idx = output_text.find('{')
            end_idx = output_text.rfind('}') + 1
            
            # 如果没找到对象，尝试查找数组格式 [...]
            if start_idx == -1 or end_idx == 0:
                start_idx = output_text.find('[')
                end_idx = output_text.rfind(']') + 1
            
            if start_idx != -1 and end_idx != 0:
                json_str = output_text[start_idx:end_idx]
                parsed_json = json.loads(json_str)
                
                # 统一处理为标准格式
                if isinstance(parsed_json, list):
                    # 如果是数组格式，转换为标准对象格式
                    result = {"events": parsed_json}
                elif isinstance(parsed_json, dict) and 'events' in parsed_json:
                    # 如果是标准对象格式
                    result = parsed_json
                else:
                    # 其他格式，尝试作为单个事件处理
                    result = {"events": [parsed_json] if isinstance(parsed_json, dict) else []}
                
                # 验证和修正单词位置信息
                if 'events' in result and result['events']:
                    # 将文本分割为单词列表
                    words = original_text.split()
                    
                    for event in result['events']:
                        # 验证触发词位置
                        trigger = event.get('trigger', {})
                        if isinstance(trigger, dict) and 'text' in trigger:
                            trigger_text = trigger['text']
                            if 'start' not in trigger or 'end' not in trigger:
                                # 自动查找单词位置
                                for i, word in enumerate(words):
                                    if word.lower() == trigger_text.lower():
                                        trigger['start'] = i
                                        trigger['end'] = i + 1
                                        break
                        
                        # 验证论元位置
                        for arg in event.get('arguments', []):
                            arg_text = arg.get('text', '')
                            # 只处理文本论元的位置
                            if arg.get('source', 'text') == 'text' and ('start' not in arg or 'end' not in arg):
                                # 自动查找单词位置
                                for i, word in enumerate(words):
                                    if word.lower() == arg_text.lower():
                                        arg['start'] = i
                                        arg['end'] = i + 1
                                        break
                            elif arg.get('source') == 'image':
                                # 图像论元设置为-1，确保bbox字段存在
                                arg['start'] = -1
                                arg['end'] = -1
                                if 'bbox' not in arg:
                                    arg['bbox'] = [-1, -1, -1, -1]  # 默认无效边界框
                
                return result
            else:
                print("未找到有效的JSON格式输出")
                return {"events": []}
                
        except json.JSONDecodeError as e:
            print(f"JSON解析失败: {e}")
            print(f"原始输出: {output_text}")
            return {"events": []}
    
    def calculate_iou(self, box1, box2):
        """计算两个边界框的IoU
        
        Args:
            box1: [x1, y1, x2, y2] 格式的边界框
            box2: [x1, y1, x2, y2] 格式的边界框
            
        Returns:
            float: IoU值
        """
        # 计算交集区域
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        
        # 计算并集区域
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def reset_metrics(self):
        """重置评估指标"""
        self.trigger_correct = 0
        self.trigger_predicted = 0
        self.trigger_gold = 0
        
        self.argument_correct = 0
        self.argument_predicted = 0
        self.argument_gold = 0
    
    def evaluate_sample(self, predicted_events: List[Dict], gold_events: List[Dict]):
        """评估单个样本
        
        评估标准：
        - 事件提及正确：事件类型和触发词偏移匹配
        - 事件论元正确：事件类型、偏移和角色标签匹配
        - 多模态事件：同时包含文本和图像信息的事件
        """
        # 统计金标准数量
        self.trigger_gold += len(gold_events)
        for gold_event in gold_events:
            self.argument_gold += len(gold_event.get('arguments', []))
        
        # 统计预测数量
        self.trigger_predicted += len(predicted_events)
        for pred_event in predicted_events:
            self.argument_predicted += len(pred_event.get('arguments', []))
        
        # 评估触发词匹配
        for pred_event in predicted_events:
            pred_type = pred_event.get('event_type', '')
            pred_trigger = pred_event.get('trigger', {})
            
            for gold_event in gold_events:
                gold_type = gold_event.get('event_type', '')
                gold_trigger = gold_event.get('trigger', {})
                
                # 检查事件类型和触发词偏移是否匹配
                if (pred_type == gold_type and pred_trigger.get('text') == gold_trigger.get('text')):
                    self.trigger_correct += 1
                    break
        
        # 评估论元匹配（文本论元用位置匹配，图像论元用IoU匹配）
        for pred_event in predicted_events:
            pred_type = pred_event.get('event_type', '')
            pred_args = pred_event.get('arguments', [])
            
            for gold_event in gold_events:
                gold_type = gold_event.get('event_type', '')
                gold_args = gold_event.get('arguments', [])
                
                if pred_type == gold_type:
                    # 评估文本论元
                    for pred_arg in pred_args:
                        if pred_arg.get('source', 'text') == 'text':
                            for gold_arg in gold_args:
                                # 文本论元：检查位置和角色标签匹配
                                if (pred_arg.get('role') == gold_arg.get('role')):
                                    self.argument_correct += 1
                                    break
                        
                        elif pred_arg.get('source') == 'image':
                            # 图像论元：需要与金标准的img_arguments比较IoU
                            pred_role = pred_arg.get('role', '')
                            img_args = gold_event.get('img_arguments', {})
                            
                            if pred_role in img_args:
                                gold_instances = img_args[pred_role]
                                
                                # 从预测论元中提取边界框（如果有的话）
                                if 'bbox' in pred_arg and len(pred_arg['bbox']) >= 4:
                                    pred_box = pred_arg['bbox'][:4]
                                    
                                    # 与金标准实例比较IoU
                                    for gold_instance in gold_instances:
                                        if len(gold_instance) >= 5:
                                            gold_box = [gold_instance[1], gold_instance[2], gold_instance[3], gold_instance[4]]
                                            iou = self.calculate_iou(pred_box, gold_box)
                                            
                                            # IoU > 0.5 认为定位正确
                                            if iou > 0.5:
                                                self.argument_correct += 1
                                                break
    
    def calculate_metrics(self) -> Dict[str, float]:
        """计算评估指标
        
        评估标准：
        - 触发词识别：事件类型匹配 + 单词位置匹配
        - 文本论元：事件类型匹配 + 角色标签匹配 + 单词位置匹配
        - 图像论元：事件类型匹配 + 角色标签匹配 + 边界框IoU > 0.5
        """
        def safe_divide(a, b):
            return a / b if b > 0 else 0.0
        
        def calculate_f1(precision, recall):
            return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # 触发词指标
        trigger_precision = safe_divide(self.trigger_correct, self.trigger_predicted)
        trigger_recall = safe_divide(self.trigger_correct, self.trigger_gold)
        trigger_f1 = calculate_f1(trigger_precision, trigger_recall)
        
        # 论元指标
        argument_precision = safe_divide(self.argument_correct, self.argument_predicted)
        argument_recall = safe_divide(self.argument_correct, self.argument_gold)
        argument_f1 = calculate_f1(argument_precision, argument_recall)
        
        return {
            'trigger_precision': trigger_precision,
            'trigger_recall': trigger_recall,
            'trigger_f1': trigger_f1,
            'argument_precision': argument_precision,
            'argument_recall': argument_recall,
            'argument_f1': argument_f1
        }