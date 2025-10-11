import json
from typing import List, Dict, Any
from utils import load_model, text_inference, get_prompt

class TextOnlyEventExtractor:
    """Text-Only事件抽取器"""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        print(f"正在加载模型: {model_path}")
        
        # 使用utils中的load_model函数加载模型
        self.model, self.processor = load_model(model_path)
        print("模型加载完成！")
        
        # 初始化评估指标
        self.reset_metrics()
    
    def extract_events_from_text(self, text: str) -> Dict[str, Any]:
        """从文本中抽取事件"""
        # 使用utils中的get_prompt函数获取提示词
        prompt = get_prompt('text_event', text)
        
        # 使用utils中的text_inference函数进行推理
        output_text = text_inference(self.model, self.processor, prompt)
        
        return self.parse_extraction_result(output_text, text)
    
    def parse_extraction_result(self, output_text: str, original_text: str) -> Dict[str, Any]:
        """解析事件抽取结果"""
        try:
            # 尝试从输出中提取JSON
            start_idx = output_text.find('{')
            end_idx = output_text.rfind('}') + 1
            
            if start_idx != -1 and end_idx != 0:
                json_str = output_text[start_idx:end_idx]
                result = json.loads(json_str)
                
                # 验证和修正偏移信息
                if 'events' in result:
                    for event in result['events']:
                        # 验证触发词偏移
                        trigger = event.get('trigger', {})
                        if isinstance(trigger, dict) and 'text' in trigger:
                            trigger_text = trigger['text']
                            if 'start' not in trigger or 'end' not in trigger:
                                # 自动查找偏移
                                start_pos = original_text.find(trigger_text)
                                if start_pos != -1:
                                    trigger['start'] = start_pos
                                    trigger['end'] = start_pos + len(trigger_text)
                        
                        # 验证论元偏移
                        for arg in event.get('arguments', []):
                            arg_text = arg.get('text', '')
                            if 'start' not in arg or 'end' not in arg:
                                # 自动查找偏移
                                start_pos = original_text.find(arg_text)
                                if start_pos != -1:
                                    arg['start'] = start_pos
                                    arg['end'] = start_pos + len(arg_text)
                
                return result
            else:
                print("未找到有效的JSON格式输出")
                return {"events": []}
                
        except json.JSONDecodeError as e:
            print(f"JSON解析失败: {e}")
            print(f"原始输出: {output_text}")
            return {"events": []}
    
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
        - 文本事件提及正确：事件类型和触发词偏移匹配
        - 文本事件论元正确：事件类型、偏移和角色标签匹配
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
        for gold_event in gold_events:
            gold_type = gold_event.get('event_type', '')
            gold_trigger = gold_event.get('trigger', {})
            
            for pred_event in predicted_events:
                pred_type = pred_event.get('event_type', '')
                pred_trigger = pred_event.get('trigger', {})
                
                # 检查事件类型和触发词偏移是否匹配
                if (pred_type == gold_type and pred_trigger.get('text') == gold_trigger.get('text')):
                    self.trigger_correct += 1
                    break
        
        # 评估论元匹配
        for pred_event in predicted_events:
            pred_type = pred_event.get('event_type', '')
            pred_args = pred_event.get('arguments', [])
            
            for gold_event in gold_events:
                gold_type = gold_event.get('event_type', '')
                gold_args = gold_event.get('arguments', [])
                
                if pred_type == gold_type:
                    for gold_arg in gold_args:
                        for pred_arg in pred_args:
                            if (pred_arg.get('role') == gold_arg.get('role')):
                                self.argument_correct += 1
                                break
    
    def calculate_metrics(self) -> Dict[str, float]:
        """计算评估指标"""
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