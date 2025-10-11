import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from prompts import get_text_event_extraction_prompt, get_multimodal_event_extraction_prompt, get_image_only_event_extraction_prompt

def load_model(model_path):
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto"
    )

    processor = AutoProcessor.from_pretrained(model_path)
    return model, processor

def get_prompt(prompt_type: str, text: str = "") -> str:
    """获取指定类型的提示词
    
    Args:
        prompt_type: 提示词类型 ('text_event', 'multimodal_event', 'image_only')
        text: 输入文本
    
    Returns:
        str: 格式化的提示词
    """
    if prompt_type == 'text_event':
        return get_text_event_extraction_prompt(text)
    elif prompt_type == 'multimodal_event':
        return get_multimodal_event_extraction_prompt(text)
    elif prompt_type == 'image_only':
        return get_image_only_event_extraction_prompt()
    else:
        raise ValueError(f"不支持的提示词类型: {prompt_type}")

def text_inference(model, processor, prompt: str) -> str:
    """纯文本推理函数
    
    Args:
        model: 加载的模型
        processor: 处理器
        prompt: 输入提示词
    
    Returns:
        str: 模型输出文本
    """
    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]
    
    # 应用聊天模板
    text_input = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    # 处理输入
    inputs = processor(
        text=[text_input],
        return_tensors="pt"
    ).to(model.device)
    
    # 生成回复
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.1,
            top_p=0.9
        )
    
    # 解码输出
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    
    return output_text

def inference(model, processor, prompt, image_path):    
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": f"{image_path}",
                },
                {"type": "text", "text": f"{prompt}"},
            ],
        }
    ]

    # Preparation for inference
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    # Inference: Generation of the output
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.1,
            top_p=0.9
        )
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return output_text
