import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

from src.data_collector import BilibiliDanmakuCollector
from src.data_cleaner import DataCleaner
from src.text_processor import TextProcessor
from src.sentiment_analyzer import SentimentAnalyzer, DictionarySentimentAnalyzer
from config import Config


st.set_page_config(
    page_title="视频弹幕情感分析系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


def load_sample_data() -> List[Dict]:
    sample_data = [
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
    return sample_data


def parse_time_to_seconds(time_str: str) -> float:
    try:
        parts = time_str.split(':')
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return float(hours) * 3600 + float(minutes) * 60 + float(seconds)
        elif len(parts) == 2:
            minutes, seconds = parts
            return float(minutes) * 60 + float(seconds)
        else:
            return 0.0
    except:
        return 0.0


def format_seconds_to_time(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def main():
    st.title("📊 视频弹幕情感分析系统")
    st.markdown("---")
    
    with st.sidebar:
        st.header("⚙️ 设置")
        
        data_source = st.radio(
            "数据来源",
            ["示例数据", "B站视频"],
            index=0
        )
        
        if data_source == "B站视频":
            video_input = st.text_input(
                "输入视频链接或BV号",
                placeholder="例如: https://www.bilibili.com/video/BV1xx411c7mD 或 BV1xx411c7mD"
            )
        
        st.markdown("---")
        st.header("🤖 模型设置")
        
        model_type = st.selectbox(
            "情感分析模型",
            ["情感词典", "朴素贝叶斯", "SVM"],
            index=0
        )
        
        analyze_button = st.button("🔍 开始分析", use_container_width=True)
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 情感分布", 
        "📉 时间趋势", 
        "☁️ 词云分析",
        "💬 弹幕列表"
    ])
    
    if analyze_button:
        with st.spinner("正在处理数据..."):
            try:
                config = Config()
                
                if data_source == "示例数据":
                    danmaku_list = load_sample_data()
                    st.success(f"✅ 已加载示例数据，共 {len(danmaku_list)} 条弹幕")
                else:
                    if not video_input:
                        st.error("请输入视频链接或BV号")
                        return
                    
                    collector = BilibiliDanmakuCollector()
                    bv_id = collector.extract_bvid(video_input)
                    
                    if not bv_id:
                        st.error("无法识别有效的BV号，请检查输入")
                        return
                    
                    danmaku_list = collector.get_danmaku_by_bvid(bv_id)
                    
                    if not danmaku_list:
                        st.error("未获取到弹幕数据，请稍后重试")
                        return
                    
                    st.success(f"✅ 已获取 {len(danmaku_list)} 条弹幕")
                
                cleaner = DataCleaner(stopwords_path=config.stopwords_path)
                cleaned_danmaku = cleaner.clean_danmaku_list(danmaku_list)
                st.info(f"📊 清洗后剩余 {len(cleaned_danmaku)} 条有效弹幕")
                
                text_processor = TextProcessor(
                    stopwords_path=config.stopwords_path,
                    sentiment_dict_path=config.sentiment_dict_path
                )
                
                all_texts = [d.get('cleaned_text', d.get('text', '')) for d in cleaned_danmaku]
                words_list = [text_processor.segment(text) for text in all_texts]
                
                if model_type == "情感词典":
                    analyzer = DictionarySentimentAnalyzer(
                        positive_words=text_processor.positive_words,
                        negative_words=text_processor.negative_words,
                        degree_words=text_processor.degree_words,
                        negative_words_list=text_processor.negative_words_list
                    )
                elif model_type == "朴素贝叶斯":
                    analyzer = SentimentAnalyzer(model_type='naive_bayes')
                else:
                    analyzer = SentimentAnalyzer(model_type='svm')
                
                sentiment_results = []
                for i, danmaku in enumerate(cleaned_danmaku):
                    text = danmaku.get('cleaned_text', danmaku.get('text', ''))
                    words = words_list[i] if i < len(words_list) else text_processor.segment(text)
                    
                    if isinstance(analyzer, DictionarySentimentAnalyzer):
                        sentiment = analyzer.predict_with_words(words)
                    else:
                        sentiment = analyzer.predict(text)
                    
                    sentiment_results.append({
                        'text': danmaku.get('text', ''),
                        'cleaned_text': text,
                        'send_time': danmaku.get('send_time', ''),
                        'user_id': danmaku.get('user_id', ''),
                        'sentiment': sentiment,
                        'words': words
                    })
                
                df = pd.DataFrame(sentiment_results)
                
                with tab1:
                    st.subheader("📈 情感分布统计")
                    
                    sentiment_counts = df['sentiment'].value_counts().reset_index()
                    sentiment_counts.columns = ['sentiment', 'count']
                    
                    color_map = {
                        'positive': '#28a745',
                        'negative': '#dc3545',
                        'neutral': '#6c757d'
                    }
                    
                    sentiment_order = ['positive', 'neutral', 'negative']
                    sentiment_labels = {
                        'positive': '积极',
                        'neutral': '中性',
                        'negative': '消极'
                    }
                    
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        if PLOTLY_AVAILABLE:
                            sentiment_counts['sentiment_cn'] = sentiment_counts['sentiment'].map(sentiment_labels)
                            fig = px.pie(
                                sentiment_counts,
                                values='count',
                                names='sentiment_cn',
                                title='情感分布饼图',
                                color='sentiment',
                                color_discrete_map=color_map,
                                hole=0.4
                            )
                            fig.update_traces(textposition='inside', textinfo='percent+label')
                            st.plotly_chart(fig, use_container_width=True)
                        elif MATPLOTLIB_AVAILABLE:
                            fig, ax = plt.subplots(figsize=(8, 6))
                            sizes = sentiment_counts['count'].values
                            labels = [sentiment_labels[s] for s in sentiment_counts['sentiment']]
                            colors = [color_map[s] for s in sentiment_counts['sentiment']]
                            ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', 
                                  startangle=90, wedgeprops=dict(width=0.4))
                            ax.set_title('情感分布饼图')
                            ax.axis('equal')
                            st.pyplot(fig)
                        else:
                            st.write("请安装 plotly 或 matplotlib 以显示图表")
                    
                    with col2:
                        st.markdown("### 📊 统计数据")
                        
                        for sent in sentiment_order:
                            if sent in sentiment_counts['sentiment'].values:
                                count = sentiment_counts[sentiment_counts['sentiment'] == sent]['count'].iloc[0]
                                pct = count / len(df) * 100
                                
                                if sent == 'positive':
                                    st.metric("😊 积极", f"{count} 条", f"{pct:.1f}%")
                                elif sent == 'neutral':
                                    st.metric("😐 中性", f"{count} 条", f"{pct:.1f}%")
                                else:
                                    st.metric("😢 消极", f"{count} 条", f"{pct:.1f}%")
                
                with tab2:
                    st.subheader("📉 情感随时间变化趋势")
                    
                    if 'send_time' in df.columns and not df['send_time'].isna().all():
                        df['time_seconds'] = df['send_time'].apply(parse_time_to_seconds)
                        df = df.sort_values('time_seconds')
                        
                        time_bins = 30
                        max_time = df['time_seconds'].max()
                        if max_time > 0:
                            bin_size = max(max_time / time_bins, 60)
                            df['time_bin'] = (df['time_seconds'] // bin_size) * bin_size
                            
                            def sentiment_to_value(sent):
                                if sent == 'positive':
                                    return 1
                                elif sent == 'negative':
                                    return -1
                                else:
                                    return 0
                            
                            df['sentiment_value'] = df['sentiment'].apply(sentiment_to_value)
                            
                            time_stats = df.groupby('time_bin').agg({
                                'sentiment': lambda x: x.value_counts().to_dict(),
                                'sentiment_value': 'mean',
                                'text': 'count'
                            }).reset_index()
                            
                            time_stats['time_label'] = time_stats['time_bin'].apply(format_seconds_to_time)
                            
                            for sent in ['positive', 'neutral', 'negative']:
                                time_stats[sent] = time_stats['sentiment'].apply(
                                    lambda x: x.get(sent, 0)
                                )
                            
                            if PLOTLY_AVAILABLE:
                                fig = go.Figure()
                                
                                fig.add_trace(go.Scatter(
                                    x=time_stats['time_label'],
                                    y=time_stats['positive'],
                                    name='积极',
                                    line=dict(color='#28a745', width=3),
                                    fill='tozeroy'
                                ))
                                
                                fig.add_trace(go.Scatter(
                                    x=time_stats['time_label'],
                                    y=time_stats['neutral'],
                                    name='中性',
                                    line=dict(color='#6c757d', width=2),
                                    fill='tozeroy'
                                ))
                                
                                fig.add_trace(go.Scatter(
                                    x=time_stats['time_label'],
                                    y=time_stats['negative'],
                                    name='消极',
                                    line=dict(color='#dc3545', width=3),
                                    fill='tozeroy'
                                ))
                                
                                fig.update_layout(
                                    title='弹幕情感随时间变化趋势',
                                    xaxis_title='视频时间',
                                    yaxis_title='弹幕数量',
                                    hovermode='x unified',
                                    legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
                                )
                                
                                st.plotly_chart(fig, use_container_width=True)
                                
                                st.markdown("---")
                                st.subheader("📊 情感倾向指数变化")
                                
                                fig2 = go.Figure()
                                fig2.add_trace(go.Scatter(
                                    x=time_stats['time_label'],
                                    y=time_stats['sentiment_value'],
                                    name='情感倾向指数',
                                    line=dict(color='#ff7f0e', width=3),
                                    fill='tozeroy'
                                ))
                                
                                fig2.add_hline(y=0, line_dash="dash", line_color="gray")
                                
                                fig2.update_layout(
                                    title='情感倾向指数（正数=积极，负数=消极）',
                                    xaxis_title='视频时间',
                                    yaxis_title='情感倾向指数',
                                    yaxis=dict(range=[-1.2, 1.2])
                                )
                                
                                st.plotly_chart(fig2, use_container_width=True)
                            elif MATPLOTLIB_AVAILABLE:
                                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
                                
                                ax1.plot(time_stats['time_label'], time_stats['positive'], 
                                        color='#28a745', label='积极', linewidth=3)
                                ax1.plot(time_stats['time_label'], time_stats['neutral'], 
                                        color='#6c757d', label='中性', linewidth=2)
                                ax1.plot(time_stats['time_label'], time_stats['negative'], 
                                        color='#dc3545', label='消极', linewidth=3)
                                ax1.set_title('弹幕情感随时间变化趋势')
                                ax1.set_xlabel('视频时间')
                                ax1.set_ylabel('弹幕数量')
                                ax1.legend()
                                ax1.tick_params(axis='x', rotation=45)
                                
                                ax2.plot(time_stats['time_label'], time_stats['sentiment_value'], 
                                        color='#ff7f0e', linewidth=3)
                                ax2.axhline(y=0, color='gray', linestyle='--')
                                ax2.set_title('情感倾向指数（正数=积极，负数=消极）')
                                ax2.set_xlabel('视频时间')
                                ax2.set_ylabel('情感倾向指数')
                                ax2.set_ylim(-1.2, 1.2)
                                ax2.tick_params(axis='x', rotation=45)
                                
                                plt.tight_layout()
                                st.pyplot(fig)
                            else:
                                st.write("请安装 plotly 或 matplotlib 以显示图表")
                        else:
                            st.info("视频时间数据不足，无法生成时间趋势图")
                    else:
                        st.info("缺少发送时间数据，无法生成时间趋势图")
                
                with tab3:
                    st.subheader("☁️ 词云分析")
                    
                    all_words = []
                    for words in words_list:
                        all_words.extend(words)
                    
                    word_freq = text_processor.get_word_freq(words_list, top_k=100)
                    
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        if word_freq:
                            try:
                                wc_array = text_processor.generate_wordcloud(
                                    word_freq,
                                    width=800,
                                    height=500,
                                    font_path=config.font_path
                                )
                                
                                if wc_array is not None:
                                    st.image(wc_array, caption='弹幕词云', use_container_width=True)
                                else:
                                    st.info("词云生成需要 wordcloud 库，请安装: pip install wordcloud")
                            except Exception as e:
                                st.error(f"词云生成失败: {e}")
                        else:
                            st.info("没有足够的词汇生成词云")
                    
                    with col2:
                        st.markdown("### 📊 高频词汇 Top 20")
                        
                        if word_freq:
                            top_words = list(word_freq.items())[:20]
                            top_df = pd.DataFrame(top_words, columns=['词汇', '词频'])
                            top_df = top_df.sort_values('词频', ascending=True)
                            
                            if PLOTLY_AVAILABLE:
                                fig = px.bar(
                                    top_df,
                                    x='词频',
                                    y='词汇',
                                    orientation='h',
                                    title='高频词汇统计',
                                    color='词频',
                                    color_continuous_scale='Viridis'
                                )
                                fig.update_layout(yaxis={'categoryorder': 'total ascending'})
                                st.plotly_chart(fig, use_container_width=True)
                            elif MATPLOTLIB_AVAILABLE:
                                fig, ax = plt.subplots(figsize=(8, 10))
                                y_pos = range(len(top_df))
                                ax.barh(y_pos, top_df['词频'].values, color='skyblue')
                                ax.set_yticks(y_pos)
                                ax.set_yticklabels(top_df['词汇'].values)
                                ax.invert_yaxis()
                                ax.set_title('高频词汇统计')
                                ax.set_xlabel('词频')
                                st.pyplot(fig)
                            else:
                                st.dataframe(top_df, use_container_width=True)
                
                with tab4:
                    st.subheader("💬 弹幕列表")
                    
                    sentiment_filter = st.selectbox(
                        "过滤情感类型",
                        ["全部", "积极", "中性", "消极"],
                        key='sentiment_filter'
                    )
                    
                    display_df = df.copy()
                    display_df['sentiment_cn'] = display_df['sentiment'].map(sentiment_labels)
                    
                    if sentiment_filter != "全部":
                        filter_map = {"积极": "positive", "中性": "neutral", "消极": "negative"}
                        display_df = display_df[display_df['sentiment'] == filter_map[sentiment_filter]]
                    
                    display_columns = ['text', 'send_time', 'sentiment_cn', 'user_id']
                    display_df = display_df[display_columns]
                    display_df.columns = ['弹幕内容', '发送时间', '情感倾向', '用户ID']
                    
                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "情感倾向": st.column_config.SelectboxColumn(
                                "情感倾向",
                                options=["积极", "中性", "消极"],
                            )
                        }
                    )
                    
                    st.markdown(f"**共 {len(display_df)} 条弹幕**")
                    
                    csv = display_df.to_csv(index=False).encode('utf-8-sig')
                    st.download_button(
                        "📥 下载弹幕数据 (CSV)",
                        csv,
                        f"danmaku_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        "text/csv",
                        key='download-csv'
                    )
                
            except Exception as e:
                st.error(f"处理过程中发生错误: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
    
    else:
        st.info("👈 请在左侧设置参数后点击「开始分析」按钮")
        
        st.markdown("""
        ## 📋 系统功能介绍
        
        本系统提供完整的视频弹幕情感分析功能：
        
        ### 1️⃣ 数据采集
        - 支持B站视频弹幕爬取
        - 输入视频链接或BV号即可获取弹幕数据
        - 采集弹幕文本、发送时间、用户ID等信息
        
        ### 2️⃣ 数据清洗
        - 去除重复弹幕
        - 过滤无意义内容（如"哈哈哈"等）
        - 处理特殊符号和颜文字
        - 全角字符转半角
        
        ### 3️⃣ 分词与特征提取
        - 使用jieba分词
        - 支持自定义词典
        - 哈工大停用词表过滤
        - 提取情感特征词
        - 统计词频生成词云
        
        ### 4️⃣ 情感分析模型
        - **情感词典法**：基于知网HowNet情感词典
        - **朴素贝叶斯**：机器学习分类器
        - **SVM**：支持向量机分类器
        - 输出：积极、消极、中性三类
        
        ### 5️⃣ 实时可视化
        - 📈 情感分布饼图
        - 📉 情感随时间变化折线图
        - ☁️ 高频词词云
        - 💬 弹幕滚动列表
        
        ---
        **提示**：点击左侧「开始分析」按钮体验示例数据分析！
        """)


if __name__ == "__main__":
    main()
