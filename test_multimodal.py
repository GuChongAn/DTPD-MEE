# -*- coding: utf-8 -*-
"""
多模态事件抽取测试脚本
"""

import json
import os
import argparse
from tqdm import tqdm
from data_loader import M2E2DataLoader
from multimodal_extractor import MultimodalEventExtractor

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='多模态事件抽取和评估')
    parser.add_argument('--model_path', type=str, default='./model/Qwen2.5-VL-7B-text-only',
                       help='模型路径')
    parser.add_argument('--dataset_root', type=str, default='./dataset/m2e2',
                       help='数据集根目录')
    parser.add_argument('--num_samples', type=int, default=0,
                       help='测试样本数量')
    parser.add_argument('--output_path', type=str, default='./multimodal_results_persudo.json',
                       help='结果输出路径')
    parser.add_argument('--image_root', type=str, default='./dataset/m2e2/m2e2_rawdata/image/image',
                       help='图像文件根目录')
    
    args = parser.parse_args()
    
    print("多模态事件抽取和评估系统")
    print("=" * 50)
    
    # 初始化多模态事件抽取器
    extractor = MultimodalEventExtractor(args.model_path)
    
    # 初始化数据加载器
    data_loader = M2E2DataLoader(args.dataset_root)
    
    # 加载multimodal数据
    data = data_loader.load_dataset('multimodal')
    
    # 测试样本
    if args.num_samples != 0:
        test_samples = data[:args.num_samples]
    else:
        test_samples = data
    results = []
    
    print(f"\n开始处理 {len(test_samples)} 个样本...")
    
    for i, sample in enumerate(tqdm(test_samples, desc="处理样本")):
        sentence = sample.get('sentence', '')
        image_name = sample.get('image_name', '')
        golden_events = sample.get('event', [])
        
        # 构建图像路径
        image_path = os.path.join(args.image_root, image_name+".jpg")

        try:
            # 抽取事件
            result = extractor.extract_events_from_multimodal(sentence, image_path)
            predicted_events = result.get('events', [])
            
            # 评估
            if golden_events:
                extractor.evaluate_sample(predicted_events, golden_events)
            
            # 保存结果
            sample_result = {
                'sample_id': i + 1,
                'sentence': sentence,
                'image_name': image_name,
                'image_path': image_path,
                'predicted_events': predicted_events,
                'golden_events': golden_events,
                'num_predicted': len(predicted_events),
                'num_golden': len(golden_events)
            }
            results.append(sample_result)
            
        except Exception as e:
            print(f"样本处理失败: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 计算最终评估指标
    metrics = extractor.calculate_metrics()
    
    print(f"\n{'='*60}")
    print("最终评估结果")
    print(f"{'='*60}")
    
    print(f"\n触发词识别:")
    print(f"  精确率: {metrics['trigger_precision']:.4f}")
    print(f"  召回率: {metrics['trigger_recall']:.4f}")
    print(f"  F1分数: {metrics['trigger_f1']:.4f}")
    
    print(f"\n论元抽取:")
    print(f"  精确率: {metrics['argument_precision']:.4f}")
    print(f"  召回率: {metrics['argument_recall']:.4f}")
    print(f"  F1分数: {metrics['argument_f1']:.4f}")
    

    
    print(f"\n统计信息:")
    print(f"  触发词 - 正确: {extractor.trigger_correct}, 预测: {extractor.trigger_predicted}, 金标准: {extractor.trigger_gold}")
    print(f"  论元 - 正确: {extractor.argument_correct}, 预测: {extractor.argument_predicted}, 金标准: {extractor.argument_gold}")
    
    # 保存结果
    final_result = {
        'metrics': metrics,
        'statistics': {
            'trigger_correct': extractor.trigger_correct,
            'trigger_predicted': extractor.trigger_predicted,
            'trigger_gold': extractor.trigger_gold,
            'argument_correct': extractor.argument_correct,
            'argument_predicted': extractor.argument_predicted,
            'argument_gold': extractor.argument_gold
        },
        'samples': results
    }
    
    with open(args.output_path, 'w', encoding='utf-8') as f:
        json.dump(final_result, f, ensure_ascii=False, indent=2)
    
    print(f"\n结果已保存到: {args.output_path}")
    print("\n✅ 多模态评估完成！")

if __name__ == "__main__":
    main()
