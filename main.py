import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_collector import BilibiliDanmakuCollector
from src.data_cleaner import DataCleaner
from src.text_processor import TextProcessor
from src.sentiment_analyzer import SentimentAnalyzer, DictionarySentimentAnalyzer
from config import Config


def main():
    print("=" * 60)
    print("      视频弹幕情感分析系统 - 命令行模式")
    print("=" * 60)
    
    config = Config()
    
    print("\n[1/5] 数据采集模块")
    print("-" * 40)
    
    video_input = input("请输入B站视频链接或BV号 (直接回车使用示例数据): ").strip()
    
    collector = BilibiliDanmakuCollector()
    
    if video_input:
        bv_id = collector.extract_bvid(video_input)
        if not bv_id:
            print("❌ 无法识别有效的BV号")
            return
        
        print(f"正在获取视频 {bv_id} 的弹幕数据...")
        danmaku_list = collector.get_danmaku_by_bvid(bv_id)
        
        if not danmaku_list:
            print("❌ 未获取到弹幕数据")
            return
        
        print(f"✅ 成功获取 {len(danmaku_list)} 条弹幕")
    else:
        print("使用示例数据...")
        danmaku_list = [
            {"text": "这个视频太精彩了！", "send_time": "00:00:10", "user_id": "user_001"},
            {"text": "讲得真好，学到了很多", "send_time": "00:00:30", "user_id": "user_002"},
            {"text": "UP主辛苦了", "send_time": "00:01:00", "user_id": "user_003"},
            {"text": "太棒了，三连支持", "send_time": "00:01:30", "user_id": "user_004"},
            {"text": "这个观点不太赞同", "send_time": "00:02:00", "user_id": "user_005"},
            {"text": "感觉一般般吧", "send_time": "00:02:30", "user_id": "user_006"},
            {"text": "解说很到位", "send_time": "00:03:00", "user_id": "user_007"},
            {"text": "节奏有点快", "send_time": "00:03:30", "user_id": "user_008"},
            {"text": "音乐很好听", "send_time": "00:04:00", "user_id": "user_009"},
            {"text": "画面质量不错", "send_time": "00:04:30", "user_id": "user_010"},
            {"text": "期待下一期", "send_time": "00:05:00", "user_id": "user_011"},
            {"text": "内容有点枯燥", "send_time": "00:05:30", "user_id": "user_012"},
            {"text": "干货满满", "send_time": "00:06:00", "user_id": "user_013"},
            {"text": "不太明白", "send_time": "00:06:30", "user_id": "user_014"},
            {"text": "感谢分享", "send_time": "00:07:00", "user_id": "user_015"},
        ]
        print(f"✅ 加载 {len(danmaku_list)} 条示例弹幕")
    
    print("\n[2/5] 数据清洗模块")
    print("-" * 40)
    
    cleaner = DataCleaner(stopwords_path=config.stopwords_path)
    cleaned_danmaku = cleaner.clean_danmaku_list(danmaku_list)
    
    print(f"原始弹幕数: {len(danmaku_list)}")
    print(f"清洗后弹幕数: {len(cleaned_danmaku)}")
    print(f"过滤掉: {len(danmaku_list) - len(cleaned_danmaku)} 条")
    
    print("\n清洗后的部分弹幕示例:")
    for i, d in enumerate(cleaned_danmaku[:3]):
        print(f"  {i+1}. 原文: {d.get('text', '')}")
        print(f"     清洗后: {d.get('cleaned_text', '')}")
    
    print("\n[3/5] 分词与特征提取")
    print("-" * 40)
    
    text_processor = TextProcessor(
        stopwords_path=config.stopwords_path,
        sentiment_dict_path=config.sentiment_dict_path
    )
    
    all_texts = [d.get('cleaned_text', d.get('text', '')) for d in cleaned_danmaku]
    words_list = [text_processor.segment(text) for text in all_texts]
    
    print("分词示例:")
    for i, (text, words) in enumerate(zip(all_texts[:5], words_list[:5])):
        print(f"  {i+1}. 原文: {text}")
        print(f"     分词: {'/'.join(words)}")
    
    all_words = []
    for words in words_list:
        all_words.extend(words)
    
    word_freq = text_processor.get_word_freq(words_list, top_k=10)
    print("\n高频词汇 Top 10:")
    for word, freq in word_freq.items():
        print(f"  {word}: {freq}次")
    
    print("\n[4/5] 情感分析")
    print("-" * 40)
    
    print("选择分析模型:")
    print("  1. 情感词典法 (默认)")
    print("  2. 朴素贝叶斯")
    print("  3. SVM")
    
    model_choice = input("请选择 (1/2/3): ").strip()
    
    if model_choice == "2":
        analyzer = SentimentAnalyzer(model_type='naive_bayes')
        print("使用朴素贝叶斯模型")
    elif model_choice == "3":
        analyzer = SentimentAnalyzer(model_type='svm')
        print("使用SVM模型")
    else:
        analyzer = DictionarySentimentAnalyzer(
            positive_words=text_processor.positive_words,
            negative_words=text_processor.negative_words,
            degree_words=text_processor.degree_words,
            negative_words_list=text_processor.negative_words_list
        )
        print("使用情感词典法")
    
    sentiment_results = []
    positive_count = 0
    negative_count = 0
    neutral_count = 0
    
    for i, danmaku in enumerate(cleaned_danmaku):
        text = danmaku.get('cleaned_text', danmaku.get('text', ''))
        words = words_list[i] if i < len(words_list) else text_processor.segment(text)
        
        if isinstance(analyzer, DictionarySentimentAnalyzer):
            sentiment = analyzer.predict_with_words(words)
        else:
            sentiment = analyzer.predict(text)
        
        if sentiment == 'positive':
            positive_count += 1
        elif sentiment == 'negative':
            negative_count += 1
        else:
            neutral_count += 1
        
        sentiment_results.append({
            'text': danmaku.get('text', ''),
            'cleaned_text': text,
            'send_time': danmaku.get('send_time', ''),
            'sentiment': sentiment
        })
    
    total = len(sentiment_results)
    print("\n情感分析结果统计:")
    print(f"  积极: {positive_count} 条 ({positive_count/total*100:.1f}%)")
    print(f"  中性: {neutral_count} 条 ({neutral_count/total*100:.1f}%)")
    print(f"  消极: {negative_count} 条 ({negative_count/total*100:.1f}%)")
    
    print("\n详细分析结果:")
    print("-" * 60)
    sentiment_map = {'positive': '积极', 'negative': '消极', 'neutral': '中性'}
    for r in sentiment_results:
        print(f"[{r['send_time']}] {r['text']:30s} -> {sentiment_map[r['sentiment']]}")
    
    print("\n" + "=" * 60)
    print("分析完成！")
    print("=" * 60)
    
    print("\n💡 提示: 运行 `streamlit run app.py` 启动Web可视化界面")


if __name__ == "__main__":
    main()
