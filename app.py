import os
import sys
import time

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

from src.data_collector import (
    BilibiliDanmakuCollector, 
    DouyinDanmakuCollector,
    create_collector,
    DanmakuCollectorError,
    NetworkError,
    ParseError,
    AntiSpiderError,
    MultiThreadDanmakuCollector
)
from src.data_cleaner import DataCleaner
from src.text_processor import TextProcessor
from src.sentiment_analyzer import SentimentAnalyzer, DictionarySentimentAnalyzer, SentimentTrendPredictor
from config import Config


st.set_page_config(
    page_title="视频弹幕情感分析系统",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    /* 主色调定义 */
    :root {
        --primary-color: #4f46e5;
        --primary-light: #818cf8;
        --primary-dark: #3730a3;
        --success-color: #10b981;
        --warning-color: #f59e0b;
        --danger-color: #ef4444;
        --neutral-color: #6b7280;
        --bg-color: #f9fafb;
        --card-bg: #ffffff;
        --border-color: #e5e7eb;
    }
    
    /* 选中标签增强样式 - 更高对比度 */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background-color: #f3f4f6;
        padding: 6px;
        border-radius: 14px;
        box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.05);
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 52px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 10px;
        gap: 6px;
        padding: 10px 18px;
        font-weight: 600;
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        border: 2px solid transparent;
        color: #4b5563;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
        color: white !important;
        box-shadow: 0 6px 20px rgba(79, 70, 229, 0.35), 0 2px 6px rgba(79, 70, 229, 0.2);
        transform: translateY(-1px);
        border: 2px solid rgba(255, 255, 255, 0.2) !important;
        font-weight: 700;
    }
    
    .stTabs [aria-selected="true"]::before {
        content: '';
        position: absolute;
        bottom: -6px;
        left: 50%;
        transform: translateX(-50%);
        width: 20px;
        height: 3px;
        background: linear-gradient(90deg, #4f46e5, #7c3aed);
        border-radius: 2px;
    }
    
    .stTabs [aria-selected="false"]:hover {
        background-color: #e5e7eb !important;
        color: #1f2937 !important;
        transform: translateY(-1px);
    }
    
    /* 侧边栏样式优化 */
    .sidebar-title {
        font-size: 1.4rem;
        font-weight: 800;
        color: #1f2937;
        margin-bottom: 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 3px solid #4f46e5;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .sidebar-section {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border-radius: 14px;
        padding: 18px;
        margin-bottom: 16px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
    }
    
    .sidebar-section-title {
        font-weight: 700;
        color: #374151;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1rem;
        padding-bottom: 8px;
        border-bottom: 2px solid #e5e7eb;
    }
    
    .sidebar-section-title svg {
        color: #4f46e5;
    }
    
    /* 按钮增强样式 - 带加载动画 */
    .stButton > button {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 16px 32px;
        font-weight: 700;
        font-size: 1.05rem;
        box-shadow: 0 4px 15px rgba(79, 70, 229, 0.35);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        width: 100%;
        border: 2px solid rgba(255, 255, 255, 0.1);
        letter-spacing: 0.5px;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #4338ca 0%, #6d28d9 100%);
        box-shadow: 0 8px 25px rgba(79, 70, 229, 0.45);
        transform: translateY(-2px);
    }
    
    .stButton > button:active {
        transform: translateY(0);
        box-shadow: 0 2px 10px rgba(79, 70, 229, 0.3);
    }
    
    /* 指标卡片样式 - 更紧凑 */
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #fafbfc 100%);
        border-radius: 14px;
        padding: 18px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.08);
        transform: translateY(-2px);
        border-color: #c7d2fe;
    }
    
    .metric-card-positive {
        border-left: 4px solid #10b981;
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
    }
    
    .metric-card-neutral {
        border-left: 4px solid #6b7280;
        background: linear-gradient(135deg, #f9fafb 0%, #f3f4f6 100%);
    }
    
    .metric-card-negative {
        border-left: 4px solid #ef4444;
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
    }
    
    /* 主标题样式 */
    .main-title {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.3rem;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    
    .subtitle {
        color: #6b7280;
        font-size: 1rem;
        margin-bottom: 1rem;
        font-weight: 500;
    }
    
    /* 分隔线样式 */
    .custom-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #4f46e5, #7c3aed, #ec4899, transparent);
        border-radius: 1px;
        margin: 1rem 0 1.5rem 0;
    }
    
    .custom-divider-thin {
        height: 1px;
        background: linear-gradient(90deg, transparent, #e5e7eb, transparent);
        margin: 0.75rem 0;
    }
    
    /* 状态徽章样式 */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 8px 18px;
        border-radius: 24px;
        font-weight: 600;
        font-size: 0.9rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
    }
    
    .status-success {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        color: #065f46;
        border: 1px solid #6ee7b7;
    }
    
    .status-warning {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        color: #92400e;
        border: 1px solid #fcd34d;
    }
    
    .status-info {
        background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
        color: #1e40af;
        border: 1px solid #93c5fd;
    }
    
    .status-loading {
        background: linear-gradient(135deg, #f3e8ff 0%, #e9d5ff 100%);
        color: #6b21a8;
        border: 1px solid #c4b5fd;
    }
    
    /* 进度条容器 */
    .progress-container {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border-radius: 12px;
        padding: 20px 24px;
        margin: 12px 0;
        border: 1px solid #e2e8f0;
    }
    
    /* 图标对齐 */
    .icon-text {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    /* 数据框样式 */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 2px 12px rgba(0, 0, 0, 0.06);
        border: 1px solid #e5e7eb;
    }
    
    /* 选择框样式 */
    .stSelectbox > div > div {
        border-radius: 10px;
        border: 2px solid #e5e7eb;
        transition: all 0.2s ease;
        background: white;
    }
    
    .stSelectbox > div > div:hover {
        border-color: #818cf8;
        box-shadow: 0 0 0 4px rgba(79, 70, 229, 0.08);
    }
    
    .stSelectbox > div > div:focus-within {
        border-color: #4f46e5;
        box-shadow: 0 0 0 4px rgba(79, 70, 229, 0.15);
    }
    
    /* 输入框样式 */
    .stTextInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #e5e7eb;
        transition: all 0.2s ease;
        background: white;
    }
    
    .stTextInput > div > div > input:hover {
        border-color: #818cf8;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #4f46e5;
        box-shadow: 0 0 0 4px rgba(79, 70, 229, 0.15);
    }
    
    /* 单选框样式 */
    .stRadio > div {
        background: linear-gradient(135deg, #f8fafc 0%, #ffffff 100%);
        border-radius: 12px;
        padding: 14px;
        border: 1px solid #e2e8f0;
    }
    
    .stRadio [data-testid="stMarkdownContainer"] p {
        font-weight: 500;
        color: #374151;
    }
    
    /* 成功/信息/错误提示框 */
    .stSuccess {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border-left: 4px solid #10b981;
        border-radius: 10px;
        padding: 14px 18px;
        border: 1px solid #a7f3d0;
    }
    
    .stInfo {
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        border-left: 4px solid #3b82f6;
        border-radius: 10px;
        padding: 14px 18px;
        border: 1px solid #bfdbfe;
    }
    
    .stError {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-left: 4px solid #ef4444;
        border-radius: 10px;
        padding: 14px 18px;
        border: 1px solid #fecaca;
    }
    
    /* 欢迎页卡片 */
    .welcome-card {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #ec4899 100%);
        border-radius: 20px;
        padding: 32px;
        color: white;
        margin-bottom: 20px;
        box-shadow: 0 10px 40px rgba(79, 70, 229, 0.35);
        position: relative;
        overflow: hidden;
    }
    
    .welcome-card::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 300px;
        height: 300px;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 50%;
    }
    
    .feature-card {
        background: linear-gradient(135deg, #ffffff 0%, #fafbfc 100%);
        border-radius: 14px;
        padding: 20px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        transition: all 0.3s ease;
        height: 100%;
    }
    
    .feature-card:hover {
        box-shadow: 0 8px 25px rgba(79, 70, 229, 0.12);
        transform: translateY(-4px);
        border-color: #c7d2fe;
        background: linear-gradient(135deg, #ffffff 0%, #f5f3ff 100%);
    }
    
    .feature-icon {
        font-size: 1.8rem;
        margin-bottom: 10px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 48px;
        height: 48px;
        background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);
        border-radius: 12px;
    }
    
    /* 加载动画样式 */
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    .loading-spinner {
        animation: spin 1s linear infinite;
    }
    
    /* 骨架屏动画 */
    @keyframes shimmer {
        0% { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }
    
    .skeleton {
        background: linear-gradient(90deg, #f0f0f0 25%, #e0e0e0 50%, #f0f0f0 75%);
        background-size: 200% 100%;
        animation: shimmer 1.5s infinite;
        border-radius: 4px;
    }
    
    /* 步骤指示器 */
    .step-indicator {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 16px;
        background: white;
        border-radius: 10px;
        margin: 8px 0;
        border-left: 3px solid #4f46e5;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    }
    
    .step-indicator.active {
        background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);
        border-left-color: #4f46e5;
    }
    
    .step-indicator.completed {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border-left-color: #10b981;
    }
    
    .step-number {
        width: 28px;
        height: 28px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.85rem;
    }
    
    .step-number.active {
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        color: white;
    }
    
    .step-number.completed {
        background: #10b981;
        color: white;
    }
    
    /* 滚动弹幕样式 */
    .danmaku-scroll-container {
        max-height: 400px;
        overflow-y: auto;
        padding-right: 8px;
    }
    
    .danmaku-scroll-container::-webkit-scrollbar {
        width: 6px;
    }
    
    .danmaku-scroll-container::-webkit-scrollbar-track {
        background: #f1f5f9;
        border-radius: 3px;
    }
    
    .danmaku-scroll-container::-webkit-scrollbar-thumb {
        background: #cbd5e1;
        border-radius: 3px;
    }
    
    .danmaku-scroll-container::-webkit-scrollbar-thumb:hover {
        background: #94a3b8;
    }
    
    .danmaku-item {
        padding: 12px 16px;
        margin: 6px 0;
        border-radius: 10px;
        border-left: 3px solid transparent;
        transition: all 0.2s ease;
    }
    
    .danmaku-item:hover {
        transform: translateX(4px);
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
    }
    
    .danmaku-item-positive {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border-left-color: #10b981;
    }
    
    .danmaku-item-neutral {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border-left-color: #6b7280;
    }
    
    .danmaku-item-negative {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-left-color: #ef4444;
    }
    
    /* 页面标题样式 */
    .section-title {
        font-size: 1.3rem;
        font-weight: 800;
        color: #1f2937;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .section-title-icon {
        width: 36px;
        height: 36px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);
        border-radius: 10px;
        font-size: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)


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
        {"text": "这个方法很实用", "send_time": "00:07:30", "user_id": "user_016"},
        {"text": "学到了新知识", "send_time": "00:08:00", "user_id": "user_017"},
        {"text": "UP主讲得很清晰", "send_time": "00:08:30", "user_id": "user_018"},
        {"text": "有点难懂，再讲一遍就好了", "send_time": "00:09:00", "user_id": "user_019"},
        {"text": "非常好的视频，收藏了", "send_time": "00:09:30", "user_id": "user_020"},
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


def create_step_indicator(step: int, total_steps: int = 5):
    steps = [
        {"step": 1, "icon": "📥", "title": "数据加载", "desc": "加载弹幕数据"},
        {"step": 2, "icon": "🧹", "title": "数据清洗", "desc": "去除重复和无效内容"},
        {"step": 3, "icon": "✂️", "title": "分词处理", "desc": "中文分词和特征提取"},
        {"step": 4, "icon": "🤖", "title": "情感分析", "desc": "模型预测情感倾向"},
        {"step": 5, "icon": "📊", "title": "可视化展示", "desc": "生成分析图表"},
    ]
    
    steps_html = '<div style="display: flex; flex-direction: column; gap: 6px;">'
    for s in steps:
        status = "completed" if s["step"] < step else ("active" if s["step"] == step else "pending")
        bg_class = "completed" if s["step"] < step else ("active" if s["step"] == step else "")
        icon_display = "✅" if s["step"] < step else ("⏳" if s["step"] == step else s["icon"])
        
        steps_html += f'''
        <div class="step-indicator {bg_class}">
            <div class="step-number {bg_class}">{icon_display if s["step"] < step else s["step"]}</div>
            <div style="flex: 1;">
                <div style="font-weight: 600; color: #1f2937; font-size: 0.9rem;">{s["icon"]} {s["title"]}</div>
                <div style="font-size: 0.8rem; color: #6b7280;">{s["desc"]}</div>
            </div>
        </div>
        '''
    steps_html += '</div>'
    return steps_html


def run_analysis_pipeline(
    data_source: str, 
    model_type: str, 
    video_input: str = None,
    video_inputs: List[str] = None,
    collect_mode: str = "single",
    max_workers: int = 4,
    cookies: str = "",
    proxies_dict: Dict = None,
    max_retries: int = 3,
    get_history: bool = True
):
    config = Config()
    
    progress_placeholder = st.empty()
    status_placeholder = st.empty()
    
    total_steps = 5
    
    with progress_placeholder.container():
        st.markdown(f"""
        <div class="progress-container">
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                <div style="font-size: 1.5rem; animation: spin 1s linear infinite;">⏳</div>
                <div>
                    <div style="font-weight: 700; color: #4f46e5; font-size: 1.1rem;">正在分析中...</div>
                    <div style="font-size: 0.85rem; color: #6b7280;">请稍候，正在处理您的请求</div>
                </div>
            </div>
            {create_step_indicator(1, total_steps)}
        </div>
        """, unsafe_allow_html=True)
    
    time.sleep(0.5)
    
    if data_source == "示例数据":
        progress_placeholder.markdown(f"""
        <div class="progress-container">
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                <div style="font-size: 1.5rem; animation: spin 1s linear infinite;">⏳</div>
                <div>
                    <div style="font-weight: 700; color: #4f46e5; font-size: 1.1rem;">正在加载示例数据...</div>
                    <div style="font-size: 0.85rem; color: #6b7280;">读取预置的弹幕数据</div>
                </div>
            </div>
            {create_step_indicator(1, total_steps)}
        </div>
        """, unsafe_allow_html=True)
        
        time.sleep(0.8)
        danmaku_list = load_sample_data()
        
        progress_placeholder.markdown(f"""
        <div class="progress-container">
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                <div style="font-size: 1.5rem; animation: spin 1s linear infinite;">⏳</div>
                <div>
                    <div style="font-weight: 700; color: #4f46e5; font-size: 1.1rem;">正在清洗数据...</div>
                    <div style="font-size: 0.85rem; color: #6b7280;">已加载 {len(danmaku_list)} 条弹幕</div>
                </div>
            </div>
            {create_step_indicator(2, total_steps)}
        </div>
        """, unsafe_allow_html=True)
        
    else:
        platform = "bilibili" if data_source == "B站视频" else "douyin"
        platform_name = "B站" if platform == "bilibili" else "抖音"
        
        if collect_mode == "多视频批量采集" and video_inputs:
            if not video_inputs or len(video_inputs) == 0:
                progress_placeholder.empty()
                st.error("❌ 请输入至少一个视频链接")
                return None
            
            num_videos = len(video_inputs)
            
            progress_placeholder.markdown(f"""
            <div class="progress-container">
                <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                    <div style="font-size: 1.5rem; animation: spin 1s linear infinite;">⏳</div>
                    <div>
                        <div style="font-weight: 700; color: #4f46e5; font-size: 1.1rem;">多线程批量采集...</div>
                        <div style="font-size: 0.85rem; color: #6b7280;">
                            准备同时采集 {num_videos} 个{platform_name}视频
                            <span style="background: #4f46e5; color: white; padding: 2px 10px; border-radius: 10px; margin-left: 8px; font-weight: 700;">
                                {max_workers} 线程并发
                            </span>
                        </div>
                    </div>
                </div>
                {create_step_indicator(1, total_steps)}
            </div>
            """, unsafe_allow_html=True)
            
            time.sleep(0.8)
            
            try:
                collector = MultiThreadDanmakuCollector(
                    max_workers=max_workers,
                    max_retries=max_retries,
                    proxies=proxies_dict,
                    cookies=cookies if cookies else None,
                    get_history_danmaku=get_history
                )
                
                video_tasks = [(vi, platform) for vi in video_inputs]
                
                progress_bar = st.progress(0, text=f"准备采集 {num_videos} 个视频...")
                
                def progress_callback(completed, total, task_id):
                    pct = int(completed / total * 100)
                    progress_bar.progress(pct, text=f"已完成 {completed}/{total} 个视频的采集...")
                
                results = collector.collect(video_tasks, progress_callback=progress_callback)
                
                summary = collector.get_summary(results)
                
                success_count = summary['success_count']
                fail_count = summary['fail_count']
                total_danmaku = summary['total_danmaku']
                
                danmaku_list = collector.get_combined_danmaku(results)
                
                progress_placeholder.markdown(f"""
                <div class="progress-container">
                    <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                        <div style="font-size: 1.5rem; animation: spin 1s linear infinite;">⏳</div>
                        <div>
                            <div style="font-weight: 700; color: #4f46e5; font-size: 1.1rem;">采集完成！合并弹幕数据...</div>
                            <div style="font-size: 0.85rem; color: #6b7280;">
                                成功: {success_count} 个 | 失败: {fail_count} 个 | 总弹幕: {total_danmaku} 条
                            </div>
                        </div>
                    </div>
                    {create_step_indicator(2, total_steps)}
                </div>
                """, unsafe_allow_html=True)
                
                if fail_count > 0:
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%); 
                                padding: 12px 16px; border-radius: 10px; border-left: 3px solid #f59e0b; margin-bottom: 10px;">
                        <div style="font-weight: 600; color: #92400e; margin-bottom: 6px;">⚠️ 部分视频采集失败</div>
                        <div style="font-size: 0.85rem; color: #b45309; line-height: 1.5;">
                            共 {fail_count} 个视频采集失败。可能原因：链接无效、网络问题、反爬限制等。
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                if not danmaku_list:
                    progress_placeholder.empty()
                    st.error("❌ 所有视频都未能成功获取弹幕数据。\n\n"
                             "可能的原因：\n"
                             "1. 视频链接无效\n"
                             "2. 视频本身没有弹幕\n"
                             "3. 网络连接问题\n"
                             "4. 反爬机制限制（建议添加Cookie）")
                    return None
                
            except Exception as e:
                progress_placeholder.empty()
                st.error(f"❌ 多线程采集失败: {str(e)[:100]}")
                return None
        
        else:
            if not video_input:
                progress_placeholder.empty()
                st.error("❌ 请输入视频链接")
                return None
            
            progress_placeholder.markdown(f"""
            <div class="progress-container">
                <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                    <div style="font-size: 1.5rem; animation: spin 1s linear infinite;">⏳</div>
                    <div>
                        <div style="font-weight: 700; color: #4f46e5; font-size: 1.1rem;">正在解析视频信息...</div>
                        <div style="font-size: 0.85rem; color: #6b7280;">从{platform_name}获取视频数据</div>
                    </div>
                </div>
                {create_step_indicator(1, total_steps)}
            </div>
            """, unsafe_allow_html=True)
        
        time.sleep(0.5)
        
        try:
            if platform == "bilibili":
                collector = BilibiliDanmakuCollector(
                    max_retries=max_retries,
                    proxies=proxies_dict,
                    cookies=cookies if cookies else None,
                    get_history_danmaku=get_history
                )
                
                bv_id = collector.extract_bvid(video_input)
                if not bv_id:
                    aid = collector.extract_aid(video_input)
                    if aid:
                        bv_id = collector._aid_to_bvid(aid)
                
                if not bv_id:
                    progress_placeholder.empty()
                    st.error("❌ 无法识别有效的BV号，请检查输入格式")
                    return None
                
                progress_placeholder.markdown(f"""
                <div class="progress-container">
                    <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                        <div style="font-size: 1.5rem; animation: spin 1s linear infinite;">⏳</div>
                        <div>
                            <div style="font-weight: 700; color: #4f46e5; font-size: 1.1rem;">正在获取弹幕数据...</div>
                            <div style="font-size: 0.85rem; color: #6b7280;">视频: {bv_id}</div>
                        </div>
                    </div>
                    {create_step_indicator(1, total_steps)}
                </div>
                """, unsafe_allow_html=True)
                
                time.sleep(1)
                danmaku_list = collector.get_danmaku_by_bvid(bv_id)
                
            else:
                collector = DouyinDanmakuCollector(
                    max_retries=max_retries,
                    proxies=proxies_dict,
                    cookies=cookies if cookies else None
                )
                
                progress_placeholder.markdown(f"""
                <div class="progress-container">
                    <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                        <div style="font-size: 1.5rem; animation: spin 1s linear infinite;">⏳</div>
                        <div>
                            <div style="font-weight: 700; color: #4f46e5; font-size: 1.1rem;">正在获取抖音弹幕...</div>
                            <div style="font-size: 0.85rem; color: #6b7280;">抖音采集稳定性较低，请耐心等待</div>
                        </div>
                    </div>
                    {create_step_indicator(1, total_steps)}
                </div>
                """, unsafe_allow_html=True)
                
                time.sleep(1)
                danmaku_list = collector.get_danmaku(video_input)
            
            if not danmaku_list:
                progress_placeholder.empty()
                st.warning(f"⚠️ 未获取到{platform_name}弹幕数据。可能的原因：\n\n"
                          f"1. 视频本身没有弹幕\n"
                          f"2. 需要登录Cookie才能获取更多数据\n"
                          f"3. {platform_name}反爬机制限制\n\n"
                          f"💡 建议：使用示例数据或添加Cookie后重试")
                return None
                
        except AntiSpiderError as e:
            progress_placeholder.empty()
            st.error(f"🚫 反爬拦截: {str(e)}\n\n"
                    f"💡 解决方案：\n"
                    f"1. 添加登录Cookie（高级设置中）\n"
                    f"2. 使用代理IP\n"
                    f"3. 降低请求频率\n"
                    f"4. 等待一段时间后重试")
            return None
            
        except NetworkError as e:
            progress_placeholder.empty()
            st.error(f"🌐 网络错误: {str(e)}\n\n"
                    f"💡 解决方案：\n"
                    f"1. 检查网络连接\n"
                    f"2. 检查代理设置\n"
                    f"3. 稍后重试")
            return None
            
        except ParseError as e:
            progress_placeholder.empty()
            st.error(f"🔍 解析错误: {str(e)}\n\n"
                    f"💡 请检查输入的视频链接格式是否正确")
            return None
            
        except Exception as e:
            progress_placeholder.empty()
            st.error(f"❌ 未知错误: {str(e)[:100]}\n\n"
                    f"💡 建议使用示例数据进行测试")
            return None
        
        progress_placeholder.markdown(f"""
        <div class="progress-container">
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                <div style="font-size: 1.5rem; animation: spin 1s linear infinite;">⏳</div>
                <div>
                    <div style="font-weight: 700; color: #4f46e5; font-size: 1.1rem;">正在清洗数据...</div>
                    <div style="font-size: 0.85rem; color: #6b7280;">已获取 {len(danmaku_list)} 条弹幕</div>
                </div>
            </div>
            {create_step_indicator(2, total_steps)}
        </div>
        """, unsafe_allow_html=True)
    
    time.sleep(0.6)
    cleaner = DataCleaner(stopwords_path=config.stopwords_path)
    cleaned_danmaku = cleaner.clean_danmaku_list(danmaku_list)
    
    progress_placeholder.markdown(f"""
    <div class="progress-container">
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
            <div style="font-size: 1.5rem; animation: spin 1s linear infinite;">⏳</div>
            <div>
                <div style="font-weight: 700; color: #4f46e5; font-size: 1.1rem;">正在分词处理...</div>
                <div style="font-size: 0.85rem; color: #6b7280;">清洗后剩余 {len(cleaned_danmaku)} 条有效弹幕</div>
            </div>
        </div>
        {create_step_indicator(3, total_steps)}
    </div>
    """, unsafe_allow_html=True)
    
    time.sleep(0.5)
    text_processor = TextProcessor(
        stopwords_path=config.stopwords_path,
        sentiment_dict_path=config.sentiment_dict_path
    )
    
    all_texts = [d.get('cleaned_text', d.get('text', '')) for d in cleaned_danmaku]
    words_list = [text_processor.segment(text) for text in all_texts]
    
    progress_placeholder.markdown(f"""
    <div class="progress-container">
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
            <div style="font-size: 1.5rem; animation: spin 1s linear infinite;">⏳</div>
            <div>
                <div style="font-weight: 700; color: #4f46e5; font-size: 1.1rem;">正在进行情感分析...</div>
                <div style="font-size: 0.85rem; color: #6b7280;">模型: {model_type} | 处理 {len(cleaned_danmaku)} 条弹幕</div>
            </div>
        </div>
        {create_step_indicator(4, total_steps)}
    </div>
    """, unsafe_allow_html=True)
    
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
    total = len(cleaned_danmaku)
    batch_size = max(1, total // 10)
    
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
        
        if (i + 1) % batch_size == 0 or (i + 1) == total:
            progress_pct = int((i + 1) / total * 100)
            progress_placeholder.markdown(f"""
            <div class="progress-container">
                <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                    <div style="font-size: 1.5rem; animation: spin 1s linear infinite;">⏳</div>
                    <div>
                        <div style="font-weight: 700; color: #4f46e5; font-size: 1.1rem;">正在进行情感分析...</div>
                        <div style="font-size: 0.85rem; color: #6b7280;">进度: {progress_pct}% ({i+1}/{total})</div>
                    </div>
                </div>
                {create_step_indicator(4, total_steps)}
            </div>
            """, unsafe_allow_html=True)
            time.sleep(0.1)
    
    progress_placeholder.markdown(f"""
    <div class="progress-container">
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
            <div style="font-size: 1.5rem;">✅</div>
            <div>
                <div style="font-weight: 700; color: #10b981; font-size: 1.1rem;">分析完成！</div>
                <div style="font-size: 0.85rem; color: #6b7280;">正在生成可视化结果</div>
            </div>
        </div>
        {create_step_indicator(5, total_steps)}
    </div>
    """, unsafe_allow_html=True)
    
    time.sleep(0.5)
    progress_placeholder.empty()
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f'<div class="status-badge status-success">✅ 已获取 {len(danmaku_list)} 条弹幕</div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="status-badge status-info">📊 清洗后剩余 {len(cleaned_danmaku)} 条有效弹幕</div>', unsafe_allow_html=True)
    
    df = pd.DataFrame(sentiment_results)
    
    return {
        'df': df,
        'words_list': words_list,
        'text_processor': text_processor,
        'config': config,
        'cleaned_danmaku': cleaned_danmaku
    }


def render_results(results: Dict):
    df = results['df']
    words_list = results['words_list']
    text_processor = results['text_processor']
    config = results['config']
    
    sentiment_counts = df['sentiment'].value_counts().reset_index()
    sentiment_counts.columns = ['sentiment', 'count']
    
    color_map = {
        'positive': '#10b981',
        'negative': '#ef4444',
        'neutral': '#6b7280'
    }
    
    sentiment_order = ['positive', 'neutral', 'negative']
    sentiment_labels = {
        'positive': '积极',
        'neutral': '中性',
        'negative': '消极'
    }
    
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 情感分布", 
        "📈 时间趋势", 
        "🔮 趋势预测",
        "☁️ 词云分析",
        "🌈 词云对比",
        "💬 弹幕列表"
    ])
    
    with tab1:
        st.markdown("""
        <div class="section-title">
            <div class="section-title-icon">📊</div>
            情感分布统计
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("""
            <div style="font-weight: 700; color: #374151; font-size: 1rem; margin-bottom: 16px; display: flex; align-items: center; gap: 8px;">
                <span>🥧</span> 情感分布饼图
            </div>
            """, unsafe_allow_html=True)
            
            if PLOTLY_AVAILABLE:
                sentiment_counts['sentiment_cn'] = sentiment_counts['sentiment'].map(sentiment_labels)
                fig = px.pie(
                    sentiment_counts,
                    values='count',
                    names='sentiment_cn',
                    title='',
                    color='sentiment',
                    color_discrete_map=color_map,
                    hole=0.4
                )
                fig.update_traces(
                    textposition='inside', 
                    textinfo='percent+label',
                    textfont=dict(size=14, weight='bold'),
                    marker=dict(line=dict(color='white', width=3))
                )
                fig.update_layout(
                    showlegend=True,
                    legend=dict(
                        orientation='h',
                        yanchor='bottom',
                        y=-0.15,
                        xanchor='center',
                        x=0.5,
                        font=dict(size=12, weight='600')
                    ),
                    margin=dict(t=10, b=100, l=20, r=20)
                )
                st.plotly_chart(fig, use_container_width=True)
            elif MATPLOTLIB_AVAILABLE:
                fig, ax = plt.subplots(figsize=(8, 6))
                sizes = sentiment_counts['count'].values
                labels = [sentiment_labels[s] for s in sentiment_counts['sentiment']]
                colors = [color_map[s] for s in sentiment_counts['sentiment']]
                ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', 
                      startangle=90, wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2))
                ax.set_title('情感分布饼图', fontsize=14, fontweight='bold')
                ax.axis('equal')
                st.pyplot(fig)
        
        with col2:
            st.markdown("""
            <div style="font-weight: 700; color: #374151; font-size: 1rem; margin-bottom: 16px; display: flex; align-items: center; gap: 8px;">
                <span>📊</span> 统计数据
            </div>
            """, unsafe_allow_html=True)
            
            pos_count = sentiment_counts[sentiment_counts['sentiment'] == 'positive']['count'].iloc[0] if 'positive' in sentiment_counts['sentiment'].values else 0
            neu_count = sentiment_counts[sentiment_counts['sentiment'] == 'neutral']['count'].iloc[0] if 'neutral' in sentiment_counts['sentiment'].values else 0
            neg_count = sentiment_counts[sentiment_counts['sentiment'] == 'negative']['count'].iloc[0] if 'negative' in sentiment_counts['sentiment'].values else 0
            total = len(df)
            
            col_pos, col_neu, col_neg = st.columns(3)
            
            with col_pos:
                st.markdown(f'''
                <div class="metric-card metric-card-positive">
                    <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 10px;">
                        <span style="font-size: 1.3rem;">😊</span>
                        <span style="color: #10b981; font-weight: 700;">积极</span>
                    </div>
                    <div style="font-size: 2.2rem; font-weight: 800; color: #1f2937;">{pos_count}</div>
                    <div style="color: #6b7280; font-size: 0.85rem; margin-top: 6px; font-weight: 500;">占比 {pos_count/total*100:.1f}%</div>
                </div>
                ''', unsafe_allow_html=True)
            
            with col_neu:
                st.markdown(f'''
                <div class="metric-card metric-card-neutral">
                    <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 10px;">
                        <span style="font-size: 1.3rem;">😐</span>
                        <span style="color: #6b7280; font-weight: 700;">中性</span>
                    </div>
                    <div style="font-size: 2.2rem; font-weight: 800; color: #1f2937;">{neu_count}</div>
                    <div style="color: #6b7280; font-size: 0.85rem; margin-top: 6px; font-weight: 500;">占比 {neu_count/total*100:.1f}%</div>
                </div>
                ''', unsafe_allow_html=True)
            
            with col_neg:
                st.markdown(f'''
                <div class="metric-card metric-card-negative">
                    <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 10px;">
                        <span style="font-size: 1.3rem;">😢</span>
                        <span style="color: #ef4444; font-weight: 700;">消极</span>
                    </div>
                    <div style="font-size: 2.2rem; font-weight: 800; color: #1f2937;">{neg_count}</div>
                    <div style="color: #6b7280; font-size: 0.85rem; margin-top: 6px; font-weight: 500;">占比 {neg_count/total*100:.1f}%</div>
                </div>
                ''', unsafe_allow_html=True)
            
            st.markdown("<div class='custom-divider-thin'></div>", unsafe_allow_html=True)
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%); padding: 14px 18px; border-radius: 10px; border-left: 3px solid #4f46e5;">
                <div style="font-weight: 700; color: #3730a3; margin-bottom: 4px;">📊 总弹幕数</div>
                <div style="font-size: 1.5rem; font-weight: 800; color: #4f46e5;">{total} 条</div>
            </div>
            """, unsafe_allow_html=True)
    
    with tab2:
        st.markdown("""
        <div class="section-title">
            <div class="section-title-icon">📈</div>
            情感随时间变化趋势
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
        
        if 'send_time' in df.columns and not df['send_time'].isna().all():
            df['time_seconds'] = df['send_time'].apply(parse_time_to_seconds)
            df_sorted = df.sort_values('time_seconds')
            
            time_bins = 30
            max_time = df_sorted['time_seconds'].max()
            if max_time > 0:
                bin_size = max(max_time / time_bins, 60)
                df_sorted['time_bin'] = (df_sorted['time_seconds'] // bin_size) * bin_size
                
                def sentiment_to_value(sent):
                    if sent == 'positive':
                        return 1
                    elif sent == 'negative':
                        return -1
                    else:
                        return 0
                
                df_sorted['sentiment_value'] = df_sorted['sentiment'].apply(sentiment_to_value)
                
                time_stats = df_sorted.groupby('time_bin').agg({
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
                    st.markdown("""
                    <div style="font-weight: 700; color: #374151; font-size: 1rem; margin-bottom: 16px; display: flex; align-items: center; gap: 8px;">
                        <span>📊</span> 情感数量变化趋势
                    </div>
                    """, unsafe_allow_html=True)
                    
                    fig = go.Figure()
                    
                    fig.add_trace(go.Scatter(
                        x=time_stats['time_label'],
                        y=time_stats['positive'],
                        name='积极',
                        line=dict(color='#10b981', width=4, shape='spline'),
                        fill='tozeroy',
                        stackgroup='one',
                        mode='lines+markers',
                        marker=dict(size=6, line=dict(width=2, color='white'))
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=time_stats['time_label'],
                        y=time_stats['neutral'],
                        name='中性',
                        line=dict(color='#6b7280', width=3, shape='spline'),
                        fill='tozeroy',
                        stackgroup='one',
                        mode='lines+markers',
                        marker=dict(size=5, line=dict(width=2, color='white'))
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=time_stats['time_label'],
                        y=time_stats['negative'],
                        name='消极',
                        line=dict(color='#ef4444', width=4, shape='spline'),
                        fill='tozeroy',
                        stackgroup='one',
                        mode='lines+markers',
                        marker=dict(size=6, line=dict(width=2, color='white'))
                    ))
                    
                    fig.update_layout(
                        title='',
                        xaxis_title='视频时间',
                        yaxis_title='弹幕数量',
                        hovermode='x unified',
                        legend=dict(
                            orientation='h',
                            yanchor='bottom',
                            y=1.02,
                            xanchor='right',
                            x=1,
                            font=dict(size=12, weight='600')
                        ),
                        margin=dict(t=10, b=50, l=20, r=20),
                        hoverlabel=dict(
                            bgcolor='white',
                            font_size=12,
                            font_family='Arial'
                        )
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("<div class='custom-divider-thin'></div>", unsafe_allow_html=True)
                    st.markdown("""
                    <div style="font-weight: 700; color: #374151; font-size: 1rem; margin-bottom: 16px; display: flex; align-items: center; gap: 8px;">
                        <span>📈</span> 情感倾向指数变化
                        <span style="font-size: 0.85rem; font-weight: 500; color: #6b7280;">（正数=积极，负数=消极）</span>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    fig2 = go.Figure()
                    fig2.add_trace(go.Scatter(
                        x=time_stats['time_label'],
                        y=time_stats['sentiment_value'],
                        name='情感倾向指数',
                        line=dict(color='#f59e0b', width=4, shape='spline'),
                        fill='tozeroy',
                        mode='lines+markers',
                        marker=dict(size=8, line=dict(width=2, color='white'))
                    ))
                    
                    fig2.add_hline(y=0, line_dash="dash", line_color="#9ca3af", line_width=2)
                    
                    fig2.update_layout(
                        title='',
                        xaxis_title='视频时间',
                        yaxis_title='情感倾向指数',
                        yaxis=dict(range=[-1.2, 1.2]),
                        margin=dict(t=10, b=50, l=20, r=20),
                        hoverlabel=dict(
                            bgcolor='white',
                            font_size=12
                        )
                    )
                    
                    st.plotly_chart(fig2, use_container_width=True)
                else:
                    st.info("请安装 plotly 以显示图表")
            else:
                st.info("视频时间数据不足，无法生成时间趋势图")
        else:
            st.info("缺少发送时间数据，无法生成时间趋势图")
    
    with tab3:
        st.markdown("""
        <div class="section-title">
            <div class="section-title-icon">🔮</div>
            情感趋势预测
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
        
        try:
            predictor = SentimentTrendPredictor()
            
            if 'time_seconds' in df.columns and not df['time_seconds'].isna().all():
                predictor.add_history_from_df(
                    df,
                    time_col='time_seconds',
                    sentiment_col='sentiment'
                )
                
                full_analysis = predictor.get_full_analysis(predict_bins=5)
                trend_analysis = full_analysis['trend_analysis']
                prediction = full_analysis['prediction']
                
                if trend_analysis['has_enough_data']:
                    col1, col2, col3 = st.columns(3)
                    
                    trend_emoji = {
                        'upward': '📈',
                        'downward': '📉',
                        'stable': '➡️'
                    }.get(trend_analysis['overall_trend'], '➡️')
                    
                    trend_text = {
                        'upward': '上升趋势',
                        'downward': '下降趋势',
                        'stable': '稳定趋势'
                    }.get(trend_analysis['overall_trend'], '稳定趋势')
                    
                    recent_trend_emoji = {
                        'improving': '↗️',
                        'worsening': '↘️',
                        'stable': '➡️'
                    }.get(trend_analysis['recent_trend'], '➡️')
                    
                    recent_trend_text = {
                        'improving': '情感改善',
                        'worsening': '情感下滑',
                        'stable': '保持稳定'
                    }.get(trend_analysis['recent_trend'], '保持稳定')
                    
                    with col1:
                        st.markdown(f'''
                        <div class="metric-card" style="border-left: 4px solid #4f46e5; background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);">
                            <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 10px;">
                                <span style="font-size: 1.3rem;">{trend_emoji}</span>
                                <span style="color: #4f46e5; font-weight: 700;">整体趋势</span>
                            </div>
                            <div style="font-size: 1.8rem; font-weight: 800; color: #1f2937;">{trend_text}</div>
                            <div style="color: #6b7280; font-size: 0.85rem; margin-top: 6px; font-weight: 500;">
                                斜率: {trend_analysis['slope']:.6f}
                            </div>
                        </div>
                        ''', unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown(f'''
                        <div class="metric-card" style="border-left: 4px solid #f59e0b; background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);">
                            <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 10px;">
                                <span style="font-size: 1.3rem;">{recent_trend_emoji}</span>
                                <span style="color: #d97706; font-weight: 700;">近期变化</span>
                            </div>
                            <div style="font-size: 1.8rem; font-weight: 800; color: #1f2937;">{recent_trend_text}</div>
                            <div style="color: #6b7280; font-size: 0.85rem; margin-top: 6px; font-weight: 500;">
                                变化值: {trend_analysis['change_between_halves']:+.3f}
                            </div>
                        </div>
                        ''', unsafe_allow_html=True)
                    
                    with col3:
                        avg_color = '#10b981' if trend_analysis['recent_average'] > 0.1 else (
                            '#ef4444' if trend_analysis['recent_average'] < -0.1 else '#6b7280'
                        )
                        avg_text = '偏积极' if trend_analysis['recent_average'] > 0.1 else (
                            '偏消极' if trend_analysis['recent_average'] < -0.1 else '中性'
                        )
                        
                        st.markdown(f'''
                        <div class="metric-card" style="border-left: 4px solid {avg_color};">
                            <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 10px;">
                                <span style="font-size: 1.3rem;">📊</span>
                                <span style="color: {avg_color}; font-weight: 700;">情感指数</span>
                            </div>
                            <div style="font-size: 1.8rem; font-weight: 800; color: #1f2937;">{trend_analysis['recent_average']:.3f}</div>
                            <div style="color: #6b7280; font-size: 0.85rem; margin-top: 6px; font-weight: 500;">
                                当前情感: {avg_text}
                            </div>
                        </div>
                        ''', unsafe_allow_html=True)
                    
                    st.markdown("<div class='custom-divider-thin'></div>", unsafe_allow_html=True)
                    
                    st.markdown("""
                    <div style="background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%); 
                                padding: 16px 20px; border-radius: 12px; border-left: 4px solid #10b981; margin-bottom: 20px;">
                        <div style="font-weight: 700; color: #065f46; font-size: 1rem; margin-bottom: 6px;">💡 趋势分析解读</div>
                        <div style="color: #047857; font-size: 0.95rem; line-height: 1.6;">
                            {trend_description}
                        </div>
                    </div>
                    """.replace('{trend_description}', trend_analysis.get('trend_description', '暂无详细分析')), unsafe_allow_html=True)
                    
                    if prediction and prediction.get('predictions'):
                        st.markdown("""
                        <div class="section-title" style="font-size: 1.1rem; margin-top: 10px;">
                            <div class="section-title-icon" style="width: 32px; height: 32px; font-size: 1rem;">🔮</div>
                            未来情感预测（基于线性回归）
                        </div>
                        """, unsafe_allow_html=True)
                        
                        col_pred1, col_pred2 = st.columns([2, 1])
                        
                        with col_pred1:
                            if PLOTLY_AVAILABLE:
                                hist_times = full_analysis['historical_data']['time_points']
                                hist_values = full_analysis['historical_data']['sentiment_values']
                                
                                pred_times = [p['time'] for p in prediction['predictions']]
                                pred_values = [p['predicted_value'] for p in prediction['predictions']]
                                
                                fig = go.Figure()
                                
                                fig.add_trace(go.Scatter(
                                    x=hist_times,
                                    y=hist_values,
                                    name='历史数据',
                                    line=dict(color='#4f46e5', width=3, shape='spline'),
                                    mode='lines+markers',
                                    marker=dict(size=8, line=dict(width=2, color='white'))
                                ))
                                
                                fig.add_trace(go.Scatter(
                                    x=pred_times,
                                    y=pred_values,
                                    name='预测数据',
                                    line=dict(color='#ec4899', width=3, shape='spline', dash='dash'),
                                    mode='lines+markers',
                                    marker=dict(size=10, line=dict(width=2, color='white'), symbol='diamond')
                                ))
                                
                                fig.add_hline(y=0, line_dash="dash", line_color="#9ca3af", line_width=2)
                                
                                fig.update_layout(
                                    title='',
                                    xaxis_title='视频时间（秒）',
                                    yaxis_title='情感指数',
                                    yaxis=dict(range=[-1.1, 1.1]),
                                    legend=dict(
                                        orientation='h',
                                        yanchor='bottom',
                                        y=1.02,
                                        xanchor='right',
                                        x=1
                                    ),
                                    margin=dict(t=10, b=40, l=20, r=20)
                                )
                                
                                st.plotly_chart(fig, use_container_width=True)
                        
                        with col_pred2:
                            st.markdown("""
                            <div style="font-weight: 700; color: #374151; font-size: 0.95rem; margin-bottom: 12px;">
                                📋 预测详情
                            </div>
                            """, unsafe_allow_html=True)
                            
                            pred_df = pd.DataFrame(prediction['predictions'])
                            pred_df['time_formatted'] = pred_df['time'].apply(
                                lambda x: format_seconds_to_time(x) if 'format_seconds_to_time' in dir() else str(int(x)) + 's'
                            )
                            pred_df['sentiment'] = pred_df['predicted_value'].apply(
                                lambda x: '积极' if x > 0.1 else ('消极' if x < -0.1 else '中性')
                            )
                            
                            display_pred = pred_df[['time_formatted', 'predicted_value', 'sentiment']].copy()
                            display_pred.columns = ['预测时间', '预测指数', '情感倾向']
                            
                            st.dataframe(
                                display_pred,
                                use_container_width=True,
                                hide_index=True
                            )
                            
                            st.markdown("<div class='custom-divider-thin'></div>", unsafe_allow_html=True)
                            
                            summary = prediction.get('sentiment_summary', {})
                            avg_pred = prediction.get('average_prediction', 0)
                            
                            st.markdown(f"""
                            <div style="background: linear-gradient(135deg, #fdf4ff 0%, #fae8ff 100%); 
                                        padding: 14px; border-radius: 10px; border-left: 3px solid #a855f7;">
                                <div style="font-weight: 700; color: #7e22ce; margin-bottom: 8px;">📊 预测摘要</div>
                                <div style="font-size: 0.85rem; line-height: 1.6; color: #581c87;">
                                    <div style="margin-bottom: 4px;"><b>平均预测指数:</b> {avg_pred:.3f}</div>
                                    <div style="margin-bottom: 4px;"><b>预测积极占比:</b> {summary.get('predicted_positive_ratio', 0):.1%}</div>
                                    <div style="margin-bottom: 4px;"><b>预测中性占比:</b> {summary.get('predicted_neutral_ratio', 0):.1%}</div>
                                    <div><b>预测消极占比:</b> {summary.get('predicted_negative_ratio', 0):.1%}</div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            confidence = prediction.get('confidence', {})
                            if not confidence.get('is_reliable', False):
                                st.markdown("""
                                <div style="background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%); 
                                            padding: 10px 12px; border-radius: 8px; border-left: 3px solid #f59e0b; margin-top: 10px;">
                                    <div style="font-size: 0.8rem; color: #92400e; font-weight: 600;">
                                        ⚠️ 数据量较少，预测仅供参考
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                else:
                    st.info("📊 历史数据点不足（需要至少5个时间点），无法进行可靠的趋势分析。\n\n"
                           "💡 建议：使用更长的视频或获取更多弹幕数据。")
            else:
                st.info("缺少时间数据，无法进行趋势预测。")
                
        except Exception as e:
            st.error(f"趋势预测分析失败: {str(e)[:100]}")
    
    with tab4:
        st.markdown("""
        <div class="section-title">
            <div class="section-title-icon">☁️</div>
            词云分析
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
        
        word_freq = text_processor.get_word_freq(words_list, top_k=100)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("""
            <div style="font-weight: 700; color: #374151; font-size: 1rem; margin-bottom: 16px; display: flex; align-items: center; gap: 8px;">
                <span>🎨</span> 弹幕词云
            </div>
            """, unsafe_allow_html=True)
            
            if word_freq:
                try:
                    wc_array = text_processor.generate_wordcloud(
                        word_freq,
                        width=800,
                        height=500,
                        font_path=config.font_path
                    )
                    
                    if wc_array is not None:
                        st.image(wc_array, use_container_width=True)
                    else:
                        st.info("词云生成需要 wordcloud 库，请安装: pip install wordcloud")
                except Exception as e:
                    st.error(f"词云生成失败: {e}")
            else:
                st.info("没有足够的词汇生成词云")
        
        with col2:
            st.markdown("""
            <div style="font-weight: 700; color: #374151; font-size: 1rem; margin-bottom: 16px; display: flex; align-items: center; gap: 8px;">
                <span>🔝</span> 高频词汇 Top 20
            </div>
            """, unsafe_allow_html=True)
            
            if word_freq:
                top_words = list(word_freq.items())[:20]
                top_df = pd.DataFrame(top_words, columns=['词汇', '词频'])
                top_df = top_df.sort_values('词频', ascending=True)
                
                if PLOTLY_AVAILABLE:
                    colors = [f'rgba(79, 70, 229, {0.3 + 0.7 * i/20})' for i in range(20)]
                    fig = px.bar(
                        top_df,
                        x='词频',
                        y='词汇',
                        orientation='h',
                        title='',
                        color='词频',
                        color_continuous_scale=['#c7d2fe', '#4f46e5']
                    )
                    fig.update_layout(
                        yaxis={'categoryorder': 'total ascending'},
                        margin=dict(t=10, b=30, l=80, r=20),
                        xaxis_title='词频',
                        yaxis_title='',
                        font=dict(size=12)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.dataframe(top_df, use_container_width=True)
    
    with tab5:
        st.markdown("""
        <div class="section-title">
            <div class="section-title-icon">🌈</div>
            情感词云对比
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
        
        st.markdown("""
        <div style="background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%); 
                    padding: 14px 18px; border-radius: 10px; border-left: 3px solid #0ea5e9; margin-bottom: 20px;">
            <div style="font-weight: 700; color: #0369a1; margin-bottom: 4px;">💡 功能说明</div>
            <div style="font-size: 0.9rem; color: #075985; line-height: 1.5;">
                分别生成积极、中性、消极三类弹幕的词云，便于对比分析不同情感倾向的词汇特征。
                不同颜色代表不同情感类型：<span style="color: #10b981; font-weight: 700;">绿色=积极</span>、
                <span style="color: #6b7280; font-weight: 700;">灰色=中性</span>、
                <span style="color: #ef4444; font-weight: 700;">红色=消极</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        try:
            sentiment_wordclouds = text_processor.generate_sentiment_wordclouds(
                words_list=words_list,
                sentiments=df['sentiment'].tolist(),
                width=600,
                height=400,
                font_path=config.font_path
            )
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                pos_count = sentiment_wordclouds.get('positive_df_count', 0) or sentiment_wordclouds.get('positive_count', 0)
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%); 
                            padding: 12px 16px; border-radius: 10px; margin-bottom: 16px; border-bottom: 3px solid #10b981;">
                    <div style="display: flex; align-items: center; justify-content: space-between;">
                        <div style="display: flex; align-items: center; gap: 8px;">
                            <span style="font-size: 1.3rem;">😊</span>
                            <span style="font-weight: 800; color: #065f46; font-size: 1rem;">积极情感</span>
                        </div>
                        <span style="background: #10b981; color: white; padding: 4px 12px; border-radius: 12px; font-weight: 700; font-size: 0.85rem;">
                            {pos_count} 条
                        </span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                if sentiment_wordclouds.get('positive') is not None:
                    st.image(sentiment_wordclouds['positive'], use_container_width=True)
                else:
                    st.info("没有足够的积极情感词汇生成词云")
                
                if sentiment_wordclouds.get('positive_freq'):
                    pos_top = list(sentiment_wordclouds['positive_freq'].items())[:10]
                    if pos_top:
                        st.markdown("<div style='font-weight: 700; color: #065f46; margin-top: 12px; margin-bottom: 8px;'>🔝 积极高频词</div>", unsafe_allow_html=True)
                        pos_text = "、".join([f"{w}({c})" for w, c in pos_top])
                        st.markdown(f"<div style='font-size: 0.85rem; color: #047857; line-height: 1.6;'>{pos_text}</div>", unsafe_allow_html=True)
            
            with col2:
                neu_count = sentiment_wordclouds.get('neutral_df_count', 0) or sentiment_wordclouds.get('neutral_count', 0)
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #f9fafb 0%, #f3f4f6 100%); 
                            padding: 12px 16px; border-radius: 10px; margin-bottom: 16px; border-bottom: 3px solid #6b7280;">
                    <div style="display: flex; align-items: center; justify-content: space-between;">
                        <div style="display: flex; align-items: center; gap: 8px;">
                            <span style="font-size: 1.3rem;">😐</span>
                            <span style="font-weight: 800; color: #374151; font-size: 1rem;">中性情感</span>
                        </div>
                        <span style="background: #6b7280; color: white; padding: 4px 12px; border-radius: 12px; font-weight: 700; font-size: 0.85rem;">
                            {neu_count} 条
                        </span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                if sentiment_wordclouds.get('neutral') is not None:
                    st.image(sentiment_wordclouds['neutral'], use_container_width=True)
                else:
                    st.info("没有足够的中性情感词汇生成词云")
                
                if sentiment_wordclouds.get('neutral_freq'):
                    neu_top = list(sentiment_wordclouds['neutral_freq'].items())[:10]
                    if neu_top:
                        st.markdown("<div style='font-weight: 700; color: #374151; margin-top: 12px; margin-bottom: 8px;'>🔝 中性高频词</div>", unsafe_allow_html=True)
                        neu_text = "、".join([f"{w}({c})" for w, c in neu_top])
                        st.markdown(f"<div style='font-size: 0.85rem; color: #4b5563; line-height: 1.6;'>{neu_text}</div>", unsafe_allow_html=True)
            
            with col3:
                neg_count = sentiment_wordclouds.get('negative_df_count', 0) or sentiment_wordclouds.get('negative_count', 0)
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%); 
                            padding: 12px 16px; border-radius: 10px; margin-bottom: 16px; border-bottom: 3px solid #ef4444;">
                    <div style="display: flex; align-items: center; justify-content: space-between;">
                        <div style="display: flex; align-items: center; gap: 8px;">
                            <span style="font-size: 1.3rem;">😢</span>
                            <span style="font-weight: 800; color: #991b1b; font-size: 1rem;">消极情感</span>
                        </div>
                        <span style="background: #ef4444; color: white; padding: 4px 12px; border-radius: 12px; font-weight: 700; font-size: 0.85rem;">
                            {neg_count} 条
                        </span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                if sentiment_wordclouds.get('negative') is not None:
                    st.image(sentiment_wordclouds['negative'], use_container_width=True)
                else:
                    st.info("没有足够的消极情感词汇生成词云")
                
                if sentiment_wordclouds.get('negative_freq'):
                    neg_top = list(sentiment_wordclouds['negative_freq'].items())[:10]
                    if neg_top:
                        st.markdown("<div style='font-weight: 700; color: #991b1b; margin-top: 12px; margin-bottom: 8px;'>🔝 消极高频词</div>", unsafe_allow_html=True)
                        neg_text = "、".join([f"{w}({c})" for w, c in neg_top])
                        st.markdown(f"<div style='font-size: 0.85rem; color: #b91c1c; line-height: 1.6;'>{neg_text}</div>", unsafe_allow_html=True)
            
            st.markdown("<div class='custom-divider-thin'></div>", unsafe_allow_html=True)
            
            st.markdown("""
            <div class="section-title" style="font-size: 1.1rem;">
                <div class="section-title-icon" style="width: 32px; height: 32px; font-size: 1rem;">📊</div>
                词汇对比分析
            </div>
            """, unsafe_allow_html=True)
            
            col_stats1, col_stats2, col_stats3 = st.columns(3)
            
            with col_stats1:
                pos_words = sentiment_wordclouds.get('positive_word_count', 0) or sentiment_wordclouds.get('positive_count', 0)
                st.metric(
                    "积极词汇总数",
                    f"{pos_words}",
                    help="积极情感弹幕中的词汇总数"
                )
            
            with col_stats2:
                neu_words = sentiment_wordclouds.get('neutral_word_count', 0) or sentiment_wordclouds.get('neutral_count', 0)
                st.metric(
                    "中性词汇总数",
                    f"{neu_words}",
                    help="中性情感弹幕中的词汇总数"
                )
            
            with col_stats3:
                neg_words = sentiment_wordclouds.get('negative_word_count', 0) or sentiment_wordclouds.get('negative_count', 0)
                st.metric(
                    "消极词汇总数",
                    f"{neg_words}",
                    help="消极情感弹幕中的词汇总数"
                )
                
        except Exception as e:
            st.error(f"情感词云对比分析失败: {str(e)[:100]}")
    
    with tab6:
        st.markdown("""
        <div class="section-title">
            <div class="section-title-icon">💬</div>
            弹幕列表
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
        
        col_filter, col_count = st.columns([3, 1])
        
        with col_filter:
            sentiment_filter = st.selectbox(
                "🎯 过滤情感类型",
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
        
        with col_count:
            st.markdown(f"""
            <div style="text-align: right; padding-top: 28px;">
                <span style="background: linear-gradient(135deg, #4f46e5, #7c3aed); 
                       color: white; padding: 8px 18px; border-radius: 20px; 
                       font-weight: 700; font-size: 0.95rem; box-shadow: 0 2px 8px rgba(79, 70, 229, 0.3);">
                    共 {len(display_df)} 条
                </span>
            </div>
            """, unsafe_allow_html=True)
        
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
        
        csv = display_df.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            "📥 下载弹幕数据 (CSV)",
            csv,
            f"danmaku_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "text/csv",
            key='download-csv'
        )


def render_welcome():
    st.markdown("""
    <div class="welcome-card">
        <h1 style="font-size: 2.2rem; font-weight: 800; margin-bottom: 0.5rem; position: relative; z-index: 1;">
            🎬 视频弹幕情感分析系统
        </h1>
        <p style="font-size: 1.1rem; opacity: 0.95; margin: 0; position: relative; z-index: 1; font-weight: 500;">
            智能采集 · 深度分析 · 实时可视化
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%); 
                padding: 16px 24px; border-radius: 12px; margin-bottom: 2rem;
                border-left: 4px solid #4f46e5; display: flex; align-items: center; gap: 16px;">
        <div style="font-size: 1.8rem;">👈</div>
        <div>
            <div style="font-weight: 700; color: #3730a3; font-size: 1rem;">开始使用</div>
            <div style="color: #6366f1; font-size: 0.95rem;">请在左侧设置参数后点击「开始分析」按钮</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="section-title">
        <div class="section-title-icon">🌟</div>
        系统功能
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📥</div>
            <h3 style="font-size: 1rem; font-weight: 800; margin-bottom: 8px; color: #1f2937;">数据采集</h3>
            <p style="color: #6b7280; font-size: 0.85rem; line-height: 1.7; font-weight: 500;">
                支持B站视频弹幕爬取，输入视频链接或BV号即可获取弹幕数据
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🧹</div>
            <h3 style="font-size: 1rem; font-weight: 800; margin-bottom: 8px; color: #1f2937;">数据清洗</h3>
            <p style="color: #6b7280; font-size: 0.85rem; line-height: 1.7; font-weight: 500;">
                自动去重、过滤无意义内容、处理特殊符号、全角转半角
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🤖</div>
            <h3 style="font-size: 1rem; font-weight: 800; margin-bottom: 8px; color: #1f2937;">情感分析</h3>
            <p style="color: #6b7280; font-size: 0.85rem; line-height: 1.7; font-weight: 500;">
                支持情感词典、朴素贝叶斯、SVM三种模型，输出积极/中性/消极三类
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("")
    col4, col5, col6 = st.columns(3)
    
    with col4:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📊</div>
            <h3 style="font-size: 1rem; font-weight: 800; margin-bottom: 8px; color: #1f2937;">情感分布</h3>
            <p style="color: #6b7280; font-size: 0.85rem; line-height: 1.7; font-weight: 500;">
                可视化展示情感分布饼图和统计数据，一目了然
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col5:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📈</div>
            <h3 style="font-size: 1rem; font-weight: 800; margin-bottom: 8px; color: #1f2937;">时间趋势</h3>
            <p style="color: #6b7280; font-size: 0.85rem; line-height: 1.7; font-weight: 500;">
                追踪情感随视频时间的变化趋势，洞察观众情绪波动
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col6:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">☁️</div>
            <h3 style="font-size: 1rem; font-weight: 800; margin-bottom: 8px; color: #1f2937;">词云分析</h3>
            <p style="color: #6b7280; font-size: 0.85rem; line-height: 1.7; font-weight: 500;">
                生成弹幕词云图，直观展示高频词汇，挖掘观众关注点
            </p>
        </div>
        """, unsafe_allow_html=True)


def main():
    st.markdown('<h1 class="main-title">🎬 视频弹幕情感分析系统</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">智能采集 · 深度分析 · 实时可视化</p>', unsafe_allow_html=True)
    st.markdown("<div class='custom-divider'></div>", unsafe_allow_html=True)
    
    with st.sidebar:
        st.markdown('<div class="sidebar-title">⚙️ 控制面板</div>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="sidebar-section">
            <div class="sidebar-section-title">
                📊 数据来源
            </div>
        """, unsafe_allow_html=True)
        
        data_source = st.radio(
            "选择数据来源",
            ["示例数据", "B站视频", "抖音视频"],
            index=0,
            label_visibility="collapsed"
        )
        
        video_inputs = []
        collect_mode = "single"
        
        if data_source in ["B站视频", "抖音视频"]:
            collect_mode = st.radio(
                "采集模式",
                ["单视频采集", "多视频批量采集"],
                index=0,
                label_visibility="visible"
            )
            
            platform_name = "B站" if data_source == "B站视频" else "抖音"
            
            if collect_mode == "单视频采集":
                if data_source == "B站视频":
                    video_input = st.text_input(
                        "🔗 输入视频链接或BV号",
                        placeholder="例如: https://www.bilibili.com/video/BV1xx411c7mD 或 BV1xx411c7mD"
                    )
                else:
                    video_input = st.text_input(
                        "🔗 输入抖音视频链接",
                        placeholder="例如: https://www.douyin.com/video/7000000000000000000 或 v.douyin.com/xxx"
                    )
                
                if video_input and video_input.strip():
                    video_inputs = [video_input.strip()]
            else:
                st.markdown("""
                <div style="background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%); 
                            padding: 10px 12px; border-radius: 8px; border-left: 3px solid #0ea5e9; margin-bottom: 12px;">
                    <div style="font-weight: 600; color: #0369a1; font-size: 0.85rem;">💡 多线程批量采集</div>
                    <div style="font-size: 0.8rem; color: #075985; line-height: 1.5; margin-top: 4px;">
                        同时采集多个视频，自动合并弹幕数据。<br>每行输入一个视频链接或BV号
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                batch_input = st.text_area(
                    f"📋 输入多个{platform_name}视频链接（每行一个）",
                    placeholder=f"例如：\nBV1xx411c7mD\nhttps://www.bilibili.com/video/BV2xx411c7mE\nBV3xx411c7mF",
                    height=120
                )
                
                if batch_input and batch_input.strip():
                    lines = batch_input.strip().split('\n')
                    video_inputs = [line.strip() for line in lines if line.strip()]
                    
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%); 
                                padding: 8px 12px; border-radius: 8px; margin-top: 8px;">
                        <div style="font-weight: 600; color: #065f46; font-size: 0.85rem;">
                            ✅ 已识别 {len(video_inputs)} 个视频
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            video_input = None
            video_inputs = []
        
        if data_source in ["B站视频", "抖音视频"]:
            st.markdown("</div>", unsafe_allow_html=True)
            
            with st.expander("⚡ 高级设置"):
                st.markdown("""
                <div style="font-size: 0.8rem; color: #6b7280; margin-bottom: 10px;">
                    以下设置为可选项，用于增强采集能力
                </div>
                """, unsafe_allow_html=True)
                
                if collect_mode == "多视频批量采集":
                    max_workers = st.slider(
                        "🔀 并发线程数",
                        min_value=1,
                        max_value=8,
                        value=4,
                        help="同时采集的视频数量，建议2-4个"
                    )
                else:
                    max_workers = 4
                
                cookies = st.text_area(
                    "🍪 Cookie (可选)",
                    placeholder="粘贴你的登录Cookie，用于获取更多历史弹幕\n\n获取方法：\n1. 登录B站/抖音\n2. 按F12打开开发者工具\n3. 点击Network标签\n4. 刷新页面，找到任意请求\n5. 复制Request Headers中的Cookie值",
                    height=100
                )
                
                proxy = st.text_input(
                    "🔌 代理IP (可选)",
                    placeholder="例如: http://127.0.0.1:7890"
                )
                
                max_retries = st.slider(
                    "🔄 最大重试次数",
                    min_value=1,
                    max_value=10,
                    value=3
                )
                
                get_history = st.checkbox(
                    "📅 获取历史弹幕 (B站需Cookie)",
                    value=True
                )
                
                st.markdown("""
                <div style="background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%); 
                            padding: 10px 14px; border-radius: 8px; border-left: 3px solid #f59e0b; margin-top: 10px;">
                    <div style="font-weight: 600; color: #92400e; font-size: 0.85rem;">💡 提示</div>
                    <div style="font-size: 0.8rem; color: #b45309; line-height: 1.5;">
                        • B站默认只能获取最新3000条弹幕<br>
                        • 登录Cookie可获取完整历史弹幕<br>
                        • 抖音采集稳定性较低，推荐使用B站<br>
                        • 多线程采集可同时处理多个视频
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            proxies_dict = None
            if proxy:
                proxies_dict = {
                    'http': proxy,
                    'https': proxy
                }
        else:
            cookies = ""
            proxy = ""
            max_retries = 3
            get_history = True
            max_workers = 4
            collect_mode = "single"
            proxies_dict = None
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("""
        <div class="sidebar-section">
            <div class="sidebar-section-title">
                🤖 模型设置
            </div>
        """, unsafe_allow_html=True)
        
        model_type = st.selectbox(
            "选择情感分析模型",
            ["情感词典", "朴素贝叶斯", "SVM"],
            index=0
        )
        
        st.markdown('<p style="font-size: 0.8rem; color: #6b7280; margin-top: 8px; font-weight: 500;">💡 情感词典法无需训练，开箱即用</p>', unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='custom-divider-thin'></div>", unsafe_allow_html=True)
        analyze_button = st.button("🔍 开始分析", use_container_width=True)
    
    if analyze_button:
        with st.container():
            results = run_analysis_pipeline(
                data_source=data_source, 
                model_type=model_type, 
                video_input=video_input if 'video_input' in locals() else None,
                video_inputs=video_inputs if 'video_inputs' in locals() else None,
                collect_mode=collect_mode if 'collect_mode' in locals() else "single",
                max_workers=max_workers if 'max_workers' in locals() else 4,
                cookies=cookies if 'cookies' in locals() else "",
                proxies_dict=proxies_dict if 'proxies_dict' in locals() else None,
                max_retries=max_retries if 'max_retries' in locals() else 3,
                get_history=get_history if 'get_history' in locals() else True
            )
            
            if results:
                render_results(results)
    else:
        if 'results' in st.session_state:
            render_results(st.session_state['results'])
        else:
            render_welcome()


if __name__ == "__main__":
    main()