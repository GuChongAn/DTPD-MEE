import json
import os
from typing import List, Dict, Any

class M2E2DataLoader:    
    def __init__(self, dataset_path: str = "./dataset/m2e2"):
        self.dataset_path = dataset_path
        self.rawdata_path = os.path.join(dataset_path, "m2e2_rawdata") 
        self.annotadata_path = os.path.join(dataset_path, "m2e2_annotations") 
        
    def load_dataset(self, dataset_type: str = "multimodal") -> List[Dict[str, Any]]:
        if dataset_type == "text_only":
            dataset = self.load_text_only_dataset()
        elif dataset_type == "image_only":
            dataset = self.load_image_only_dataset()
        elif dataset_type == "multimodal":
            dataset = self.load_multimodal_dataset()
        else:
            raise ValueError(f"不支持的数据集类型: {dataset_type}")
        return dataset

    def load_text_only_dataset(self) -> Dict[str, Any]:
        text_only_dataset = []
        with open(os.path.join(self.annotadata_path, "text_only_event.json"), 'r', encoding='utf-8') as f:
            dataset = json.load(f)
            for item in dataset:
                if len(item['golden-event-mentions']) == 0:
                    continue
                temp_item = {}
                temp_item['sentence'] = item['sentence']
                temp_item['event'] = item['golden-event-mentions']
                text_only_dataset.append(temp_item)
        print(f"Load m2e2 text-only dataset, {len(text_only_dataset)} samples, {sum([len(item['event']) for item in text_only_dataset])} event")
        return text_only_dataset

    def load_image_only_dataset(self) -> Dict[str, Any]:
        image_only_dataset = []
        with open(os.path.join(self.annotadata_path, "image_only_event.json"), 'r', encoding='utf-8') as f:
            dataset = json.load(f)
            for key, value in dataset.items():
                temp_item = {}
                temp_item['image_name'] = [key]
                temp_item['event'] = {
                    "event_type": value['event_type'],
                    "arguments": value['role']
                }
                image_only_dataset.append(temp_item)
        print(f"Load m2e2 image-only dataset, {len(image_only_dataset)} samples")
        return image_only_dataset
        
    def load_multimodal_dataset(self) -> Dict[str, Any]:
        crossmedia_dataset = []
        with open(os.path.join(self.annotadata_path, "crossmedia_coref.txt"), 'r', encoding='utf-8') as f:
            for line in f.readlines():
                line_split = line.strip().split("\t")
                crossmedia_dataset.append(line_split)
        
        multimodal_dataset = []
        
        # 加载所有相关数据文件
        with open(os.path.join(self.annotadata_path, "image_multimedia_event.json"), 'r', encoding='utf-8') as f:
            image_multimedia_dataset = json.load(f)
        with open(os.path.join(self.annotadata_path, "text_multimedia_event.json"), 'r', encoding='utf-8') as f:
            dataset = json.load(f)
            text_multimedia_dataset = {}
            for item in dataset:
                text_multimedia_dataset[item['sentence_id']] = item
        
        # 加载image_only和text_only数据
        with open(os.path.join(self.annotadata_path, "image_only_event.json"), 'r', encoding='utf-8') as f:
            image_only_dataset = json.load(f)
        with open(os.path.join(self.annotadata_path, "text_only_event.json"), 'r', encoding='utf-8') as f:
            text_only_dataset = json.load(f)
            text_only_dict = {}
            for item in text_only_dataset:
                text_only_dict[item['sentence_id']] = item

        # 记录已处理的图像和文本，避免重复
        processed_images = set()
        processed_texts = set()
        
        # 处理有跨媒体映射的数据
        for cross_list in crossmedia_dataset:
            temp_item = {}
            temp_text = text_multimedia_dataset[cross_list[0]]
            image_id = cross_list[1].rsplit('.', 1)[0]
            temp_img = image_multimedia_dataset[image_id]
            temp_cross = cross_list[2]
            
            temp_item['sentence'] = temp_text['sentence']
            temp_item['image_name'] = image_id
            temp_item['event'] = temp_text['golden-event-mentions'].copy()  # 使用copy避免修改原数据
            
            # 标记图像和文本已处理
            processed_images.add(image_id)
            processed_texts.add(cross_list[0])
            
            if temp_item['event']:
                temp_item['event'][0]['source_type'] = 'text_only'
                if temp_item['event'][0]['event_type'] == temp_cross:
                    temp_item['event'][0]['img_arguments'] = temp_img['role']
                    temp_item['event'][0]['source_type'] = 'multimodal'
                if temp_img['event_type'] != temp_cross:
                    temp_item['event'].append({
                        "event_type": temp_img['event_type'],
                        "img_arguments": temp_img['role'],
                        'source_type': 'image_only',
                    })
            else:
                # 如果文本没有事件，只添加图像事件
                temp_item['event'] = [{
                    "event_type": temp_img['event_type'],
                    "img_arguments": temp_img['role'],
                    'source_type': 'image_only',
                }]
            
            multimodal_dataset.append(temp_item)
        
        # 处理没有对应文本的独立图像事件
        for image_id, image_data in image_multimedia_dataset.items():
            if image_id not in processed_images:
                temp_item = {
                    'sentence': f'图像事件: {image_id}',  # 为独立图像创建描述性文本
                    'image_name': image_id,
                    'event': [{
                        "event_type": image_data['event_type'],
                        "img_arguments": image_data['role'],
                        'source_type': 'image_only',
                    }]
                }
                multimodal_dataset.append(temp_item)
        
        # 处理没有对应图像的独立文本事件
        for text_id, text_data in text_multimedia_dataset.items():
            if text_id not in processed_texts:
                # 只处理有事件的文本
                if text_data.get('golden-event-mentions'):
                    temp_item = {
                        'sentence': text_data['sentence'],
                        'image_name': '',  # 没有对应图像
                        'event': []
                    }
                    
                    # 添加所有文本事件
                    for event in text_data['golden-event-mentions']:
                        event_copy = event.copy()
                        event_copy['source_type'] = 'text_only'
                        temp_item['event'].append(event_copy)
                    
                    multimodal_dataset.append(temp_item)
        
        # 检查并补充image_only数据集中的遗漏事件（仅补充已处理图像的遗漏事件）
        for image_id, image_data in image_only_dataset.items():
            if image_id in processed_images:
                # 图像已在multimedia中处理，检查是否有遗漏的事件
                for item in multimodal_dataset:
                    if item['image_name'] == image_id:
                        # 检查image_only中的事件是否已存在
                        existing_event_types = [e.get('event_type') for e in item['event']]
                        if image_data['event_type'] not in existing_event_types:
                            # 添加遗漏的图像事件
                            item['event'].append({
                                "event_type": image_data['event_type'],
                                "img_arguments": image_data['role'],
                                'source_type': 'image_only',
                            })
                        break
        
        # 检查并补充text_only数据集中的遗漏事件（仅补充已处理文本的遗漏事件）
        for text_id, text_data in text_only_dict.items():
            if text_data.get('golden-event-mentions') and text_id in processed_texts:
                # 文本已在multimedia中处理，检查是否有遗漏的事件
                multimedia_text = text_multimedia_dataset.get(text_id)
                if multimedia_text:
                    # 找到对应的multimodal_dataset项
                    for item in multimodal_dataset:
                        if item.get('sentence') == multimedia_text['sentence']:
                            # 检查text_only中的事件是否已存在
                            existing_events = item['event']
                            for text_event in text_data['golden-event-mentions']:
                                # 检查事件是否已存在（通过event_type和trigger比较）
                                event_exists = False
                                for existing_event in existing_events:
                                    if (existing_event.get('event_type') == text_event.get('event_type') and 
                                        existing_event.get('trigger', {}).get('text') == text_event.get('trigger', {}).get('text')):
                                        event_exists = True
                                        break
                                
                                if not event_exists:
                                    # 添加遗漏的文本事件
                                    event_copy = text_event.copy()
                                    event_copy['source_type'] = 'text_only'
                                    item['event'].append(event_copy)
                            break
        
        # 统计信息
        total_events = sum([len(item['event']) for item in multimodal_dataset])
        multimodal_events = sum([len([e for e in item['event'] if e.get('source_type') == 'multimodal']) for item in multimodal_dataset])
        text_only_events = sum([len([e for e in item['event'] if e.get('source_type') == 'text_only']) for item in multimodal_dataset])
        image_only_events = sum([len([e for e in item['event'] if e.get('source_type') == 'image_only']) for item in multimodal_dataset])
        
        # 统计补充的事件数量
        supplemented_image_events = 0
        supplemented_text_events = 0
        
        for item in multimodal_dataset:
            for event in item['event']:
                if event.get('source_type') == 'image_only' and item['image_name'] in processed_images:
                    supplemented_image_events += 1
                elif event.get('source_type') == 'text_only':
                    # 检查是否是补充的文本事件（通过检查是否有对应的图像）
                    if item.get('image_name'):  # 有图像说明是补充的
                        supplemented_text_events += 1
        
        print(f"Load m2e2 multimodal dataset (仅包含multimedia数据及补充的遗漏事件):")
        print(f"  样本数: {len(multimodal_dataset)}")
        print(f"  总事件数: {total_events}")
        print(f"  多模态事件: {multimodal_events}")
        print(f"  纯文本事件: {text_only_events}")
        print(f"  纯图像事件: {image_only_events}")
        print(f"  跨媒体处理的图像数: {len(processed_images)}")
        print(f"  multimedia独立图像数: {len(image_multimedia_dataset) - len(processed_images)}")
        print(f"  image_only补充事件数: {supplemented_image_events}")
        print(f"  跨媒体处理的文本数: {len(processed_texts)}")
        print(f"  multimedia独立文本数: {len([t_id for t_id in text_multimedia_dataset.keys() if t_id not in processed_texts and text_multimedia_dataset[t_id].get('golden-event-mentions')])}")
        print(f"  text_only补充事件数: {supplemented_text_events}")
        print(f"  数据源: multimedia + 补充遗漏事件")
        
        return multimodal_dataset

