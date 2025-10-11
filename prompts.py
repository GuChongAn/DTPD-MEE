# -*- coding: utf-8 -*-
"""
提示词模板文件
包含各种任务的提示词模板
"""

def get_text_event_extraction_prompt(text: str) -> str:
    """获取文本事件抽取提示词"""
    
    prompt = f"""
你是一个专业的事件抽取专家。请从给定的文本中抽取事件信息。

重要提示：
1. 事件触发词和论元文本都应该和输入文本的内容直接对应，不能有任何解释或补充。
2. 必须提供准确的单词偏移位置。
3. 输出的一定要按照下面给定的格式，将多个事件放在json的"events"属性下的数组中

事件类型包括：
- Movement:Transport (移动：运输) - 论元角色：Agent(执行者), Artifact(运输物), Destination(目的地), Origin(起点)
- Conflict:Attack (冲突：攻击) - 论元角色：Attacker(攻击者), Target(目标), Instrument(工具), Place(地点)
- Conflict:Demonstrate (冲突：示威) - 论元角色：Entity(实体), Police(警察), Instrument(工具)
- Justice:Arrest-Jail (司法：逮捕监禁) - 论元角色：Agent(执行者), Person(人物), Instrument(工具), Place(地点)
- Contact:Phone-Write (接触：电话写信) - 论元角色：Entity(实体), Instrument(工具)
- Contact:Meet (接触：会面) - 论元角色：Participant(参与者), Place(地点)
- Life:Die (生命：死亡) - 论元角色：Victim(受害者), Agent(执行者), Instrument(工具), Place(地点)
- Transfer:Money (转移：金钱) - 论元角色：Money(金钱)

现在请分析以下文本：
{text}

请按照以下JSON格式输出事件抽取结果：
{{
    "events": [
        {{
            "event_type": "事件类型",
            "trigger": {{
                "text": "触发词",
                "start": 起始单词位置(从0开始),
                "end": 结束单词位置(不包含)
            }},
            "arguments": [
                {{
                    "role": "角色类型",
                    "text": "实体文本",
                    "start": 起始单词位置(从0开始),
                    "end": 结束单词位置(不包含)
                }}
            ]
        }}
    ]
}}

注意：位置索引是基于单词分割的，不是字符位置。例如句子"Two Chicago police officers take"中，"Two"的位置是0，"Chicago"的位置是1，"police"的位置是2。

如果没有发现事件，请返回空的events数组。
"""
    return prompt

def get_multimodal_event_extraction_prompt(text: str) -> str:
    """获取多模态事件抽取提示词"""
    
    prompt = f"""
你是一个专业的多模态事件抽取专家。请从给定的文本和图像中抽取事件信息。

重要提示：
1. 需要同时分析文本和图像内容
2. 事件可能只在文本中、只在图像中，或者同时在文本和图像中出现
3. 提供准确的文本偏移位置和图像区域信息

事件类型包括：
- Movement:Transport (移动：运输) - 论元角色：Agent(执行者), Artifact(运输物), Destination(目的地), Origin(起点)
- Conflict:Attack (冲突：攻击) - 论元角色：Attacker(攻击者), Target(目标), Instrument(工具), Place(地点)
- Conflict:Demonstrate (冲突：示威) - 论元角色：Entity(实体), Police(警察), Instrument(工具)
- Justice:Arrest-Jail (司法：逮捕监禁) - 论元角色：Agent(执行者), Person(人物), Instrument(工具), Place(地点)
- Contact:Phone-Write (接触：电话写信) - 论元角色：Entity(实体), Instrument(工具)
- Contact:Meet (接触：会面) - 论元角色：Participant(参与者), Place(地点)
- Life:Die (生命：死亡) - 论元角色：Victim(受害者), Agent(执行者), Instrument(工具), Place(地点)
- Transfer:Money (转移：金钱) - 论元角色：Money(金钱)

现在请分析以下文本和图像：
文本：{text}

请按照以下JSON格式输出事件抽取结果：
{{
    "events": [
        {{
            "event_type": "事件类型",
            "trigger": {{
                "text": "触发词",
                "start": 起始单词位置(从0开始),
                "end": 结束单词位置(不包含)
            }},
            "arguments": [
                {{
                    "role": "角色类型",
                    "text": "实体文本",
                    "start": 起始单词位置(从0开始),
                    "end": 结束单词位置(不包含),
                    "source": "text"
                }},
                {{
                    "role": "角色类型",
                    "text": "实体描述",
                    "start": -1,
                    "end": -1,
                    "source": "image",
                    "bbox": [x1, y1, x2, y2]
                }}
            ]
        }}
    ]
}}

重要说明：
1. 对于文本论元：使用单词位置索引，source设为"text"
2. 对于图像论元：start和end设为-1，source设为"image"，添加bbox字段
3. bbox格式：[x1, y1, x2, y2]，其中(x1,y1)是左上角，(x2,y2)是右下角
4. 坐标值为像素位置，基于图像的实际尺寸
"""
    return prompt

def get_image_only_event_extraction_prompt() -> str:
    """获取纯图像事件抽取提示词"""
    
    prompt = """
你是一个专业的图像事件抽取专家。请从给定的图像中抽取事件信息。

重要提示：
1. 仔细观察图像中的人物、物体、动作和场景
2. 识别图像中发生的主要事件
3. 确定事件类型和相关的论元角色
4. 只抽取图像中明确可见的事件和实体

事件类型包括：
- Movement:Transport (移动：运输) - 论元角色：Agent(执行者), Artifact(运输物), Destination(目的地), Origin(起点)
- Conflict:Attack (冲突：攻击) - 论元角色：Attacker(攻击者), Target(目标), Instrument(工具), Place(地点)
- Conflict:Demonstrate (冲突：示威) - 论元角色：Entity(实体), Police(警察), Instrument(工具)
- Justice:Arrest-Jail (司法：逮捕监禁) - 论元角色：Agent(执行者), Person(人物), Instrument(工具), Place(地点)
- Contact:Phone-Write (接触：电话写信) - 论元角色：Entity(实体), Instrument(工具)
- Contact:Meet (接触：会面) - 论元角色：Participant(参与者), Place(地点)
- Life:Die (生命：死亡) - 论元角色：Victim(受害者), Agent(执行者), Instrument(工具), Place(地点)
- Transfer:Money (转移：金钱) - 论元角色：Money(金钱)

请按照以下JSON格式输出事件抽取结果：
{
    "event_type": "事件类型",
    "role": {
        "角色类型1": [
            [
                "1",
                x1坐标,
                y1坐标,
                x2坐标,
                y2坐标
            ]
        ],
        "角色类型2": [
            [
                "1",
                x1坐标,
                y1坐标,
                x2坐标,
                y2坐标
            ],
            [
                "2",
                x1坐标,
                y1坐标,
                x2坐标,
                y2坐标
            ]
        ]
    }
}

重要说明：
1. 每个论元角色对应一个数组，包含该角色的所有实例
2. 每个实例用5个元素的数组表示：["实例ID", x1, y1, x2, y2]
3. (x1, y1)是边界框的左上角坐标，(x2, y2)是右下角坐标
4. 坐标值为像素位置，基于图像的实际尺寸
5. 如果同一角色有多个实例，使用不同的实例ID（"1", "2", "3"等）

如果图像中没有发现明确的事件，请返回：{"event_type": null, "role": {}}
"""
    return prompt