import streamlit as st
import requests
import os
from dotenv import load_dotenv
from PIL import Image # 用於驗證照片是否存在

# =========================
# 1. 載入環境變數與頁面設定
# =========================
load_dotenv("frontend.env")
api_url = os.getenv("API_URL", "http://localhost:8000/chat")

st.set_page_config(
    page_title="劉宸羽面試系統",
    page_icon="🤖",
    layout="wide"  # 使用寬版排版，方便左右分欄
)

# =========================
# 2. 定義變數與路徑
# =========================
# 您的一吋照片檔案路徑，放在 app.py 旁邊即可
# 建議圖片為正方形 (e.g. 150x150 px)
USER_PHOTO_PATH = os.getenv("USER_PHOTO_PATH", "./my_photo.jpg")

# 如果照片不存在，可以使用一個預設的 Agent 圖示字串或 URL
# 這裡預設您的照片必定存在於 USER_PHOTO_PATH

# =========================
# 3. 自定義 CSS 美化
# =========================
st.markdown("""
    <style>
    /* 履歷標題區區塊 */
    .resume-header {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 10px solid #2e77d0;
        margin-bottom: 20px;
    }
    
    /* 利用 Flexbox 讓文字在左，照片在右 */
    .header-container {
        display: flex;
        align-items: center;
        justify-content: space-between;
        width: 100%;
    }
    
    /* 文字區塊，佔滿左邊 */
    .header-text {
        flex: 1;
        padding-right: 20px;
    }
    
    /* 照片區塊，固定大小並保持正方形 */
    .header-photo {
        width: 120px; /* 大約一吋的視覺大小 */
        height: 120px;
        border-radius: 10px; /* 圓角 */
        object-fit: cover; /* 確保圖片不變形填滿 */
        border: 2px solid #ddd;
    }

    .section-title {
        color: #2e77d0;
        border-bottom: 2px solid #2e77d0;
        padding-bottom: 5px;
        margin-top: 20px;
        margin-bottom: 10px;
        font-weight: bold;
    }
    .skill-tag {
        display: inline-block;
        background-color: #e1e4e8;
        padding: 2px 10px;
        border-radius: 15px;
        margin: 2px;
        font-size: 0.85em;
        color: #24292e;
    }
    </style>
""", unsafe_allow_html=True)

# =========================
# 4. 建立左右分欄
# =========================
col_resume, col_chat = st.columns([2.2, 1.8])  # 稍微調整比例讓履歷寬一點

# =========================
# 5. 左半邊：履歷展示區
# =========================
with col_resume:
    # --- 需求 1: 標題右側放上一吋照片 ---
    
    # 讀取本地圖片並轉換為 HTML 可用的 Base64 格式 (Streamlit 渲染 HTML 圖片的標準作法)
    import base64
    def get_base64_of_bin_file(bin_file):
        with open(bin_file, 'rb') as f:
            data = f.read()
        return base64.b64encode(data).decode()

    # 預設照片路徑的容錯處理
    if os.path.exists(USER_PHOTO_PATH):
        try:
            img_base64 = get_base64_of_bin_file(USER_PHOTO_PATH)
            image_html = f'<img src="data:image/png;base64,{img_base64}" class="header-photo">'
        except Exception as e:
            image_html = f'<div class="header-photo" style="background:#ddd; display:flex; align-items:center; justify-content:center;">無此檔案</div>'
    else:
        # 如果檔案不存在，用一個灰色的區塊代替
        image_html = f'<div class="header-photo" style="background:#ddd; display:flex; align-items:center; justify-content:center;">無照片</div>'

    # 組合完整的標題 HTML
    st.markdown(f"""
        <div class="resume-header">
            <div class="header-container">
                <div class="header-text">
                    <h1 style='margin:0;'>
                        劉宸羽 ChenYu Liu
                    </h1>
                    <p style='font-size:1.2em; color:#555;'>
                        擁有 3 年軟體開發經驗和 1.5 年實務作經驗。<br>
                        專攻影像處理和 AI 應用系統、研究新穎的影像檢測軟體解決方案。
                    </p>
                    <p> 📧 C24152684@gmail.com | 📱 +886 908660713 </p>
                </div>
                {image_html}
            </div>
        </div>
    """, unsafe_allow_html=True)

    # --- 工作經驗 --- (後面沒變動，省略以縮短長度)
    st.markdown('<div class="section-title">💼 工作經驗</div>', unsafe_allow_html=True)
    st.markdown("""
    **仁寶電腦工業股份有限公司** (Compal Electronics) | 軟體研發工程師  
    *2024年6月 – 2025年10月* - **工廠影像瑕疵檢測系統**：  
      改善影像對齊演算法，誤判率降低 37%，並設計深度影像 AOI 檢測流程  
    - **RAG 規範文件檢索系統**：  
      將文件進行 embedded 處理，並支援使用者權限控制，提升檢索品質  
    - **專案管理**：  
      為團隊配置管理 Git 開發分支，與前後端、AI 工程師合作，整合工廠實時監控良率系統   

    **中華電信學院** (Chunghwa Telecom) | 助教講師  
    *2022年8月* 「人工智慧完整入門 9 堂課」中擔任助教講師，講授 Python 程式、機器學習、YOLO 物件偵測的應用。  
    """)

    # --- 重點專案 ---
    st.markdown('<div class="section-title">🚀 重點專案</div>', unsafe_allow_html=True)
    st.markdown("""
    - **基於 2D AI 與 3D 深度影像的廠瑕疵檢測系統**：  
      改善 OpenCV 影像對演算法流程，降低 37% False Negative 誤判率。  
      設計 2D 與 3D 影像動對校正演算法，並開發 3D 深度 AOI 檢測流程。  
      使用 PostgreSQL 串接 Server 與大量設備的資料庫，優化使用者設定功能。  
    - **應用 RAG 架構和 LLM 的工廠規範文件檢索系統**：  
      應用 LlamaIndex 對廠區 SOP 文件做 chunk、embedding 等處理。  
      使用 MySQL 儲存使用者權限資訊，串接前端 streamlit 與後端 FlaskAPI，根據不同權限，提供特定的回答，提升作業效率同時兼顧文件機密性。  
    - **基於深度和梯度角變化的交通違規偵測**：  
      車輛違規行為的自動化偵測系統，結合物件偵測、物件追蹤、3D 深度模型。  
    - **基於車道線預測的行車速度偵測系統**：  
      車輛超速行為的偵測系統，結合車道線預測、影像處理、演算法設計。  
    - **應用 RAG 架構的個人問答 Chatbot**：  
      本系統，實作個人 RAG 專案，應用 LlamaIndex, Redis, Streamlit, FastAPI 實驗模擬面試問答。
    """)

    # --- 技能 ---
    st.markdown('<div class="section-title">🛠 技能</div>', unsafe_allow_html=True)
    skills = ["Python", "C++", "SQL", "GitLab", "Docker", "Linux", "Image Processing", "Deep Learning"]
    skill_html = "".join([f'<span class="skill-tag">{s}</span>' for s in skills])
    st.markdown(skill_html, unsafe_allow_html=True)

    # --- 學歷 ---
    st.markdown('<div class="section-title">🎓 學歷</div>', unsafe_allow_html=True)
    st.markdown("""
    **國立政治大學 (NCCU)** 資訊科學 碩士  

    **國立臺北大學 (NTPU)** 資訊工程 學士  
    """)

# =========================
# 6. 右半邊：AI 面試助理對話區
# =========================
with col_chat:
    st.subheader("💬 AI 面試問答")

    # 初始化對話狀態
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 顯示對話歷史
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            # 需求 2: 回答留言的頭像改成我
            # 這裡在 assistant 回答時，傳入照片的路徑作為 avatar
            avatar_content = USER_PHOTO_PATH if msg["role"] == "assistant" else None
            
            with st.chat_message(msg["role"], avatar=avatar_content):
                st.markdown(msg["content"])

    # 聊天輸入框
    if prompt := st.chat_input("您可以詢問關於我的技術專案、學歷背景或工作成效..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)

            # 需求 2: 回答留言的頭像改成我
            # 傳入 USER_PHOTO_PATH
            with st.chat_message("assistant", avatar=USER_PHOTO_PATH):
                with st.spinner("思考中..."):
                    try:
                        # 呼叫後端 FastAPI
                        res = requests.post(api_url, json={"message": prompt})
                        data = res.json()
                        reply = data["reply"]
                        st.markdown(reply)
                        
                        # 顯示來源
                        with st.expander("🔍 檢索來源資訊"):
                            for s in data["sources"]:
                                st.write(f"得分: {s['score']:.4f}")
                                st.info(s['text'] + "...")
                        
                        # 儲存 AI 回覆
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                    except Exception as e:
                        st.error("連線錯誤，請確認後端是否啟動。")