import streamlit as st
import os
import yt_dlp
from dotenv import load_dotenv
from youtube_rag_pipeline import YouTubeRAGPipeline# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="YouTube Q&A Assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# LOAD API KEY
# -------------------------------
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Streamlit Cloud fallback
if not GEMINI_API_KEY:
    try:
        GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    except Exception:
        st.error("❌ GEMINI_API_KEY not found. Add it in .env locally or Streamlit Secrets while deploying.")
        st.stop()

# -------------------------------
# SIDEBAR SETTINGS
# -------------------------------
st.sidebar.title("⚙️ Settings")

whisper_model = st.sidebar.radio(
    "Model for processing",
    ["tiny", "base", "small"],
    format_func=lambda x: {
        "tiny": "Tiny ⚡ (Fast, low accuracy)",
        "base": "Base ⚖️ (Balanced)",
        "small": "Small 🎯 (High accuracy)"
    }[x]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "💡 Model Guide:\n"
    "- Tiny → Fastest\n"
    "- Base → Balanced\n"
    "- Small → Best accuracy"
)

# -------------------------------
# LOAD PIPELINE
# -------------------------------
@st.cache_resource
def load_pipeline(model, api_key):
    return YouTubeRAGPipeline(
        api_key=api_key,
        whisper_model=model,
        use_gpu=False
    )

pipeline = load_pipeline(whisper_model, GEMINI_API_KEY)

# -------------------------------
# TITLE
# -------------------------------
st.title("🎬 YouTube RAG Assistant")

# -------------------------------
# TABS
# -------------------------------
tab1, tab2, tab3 = st.tabs(["📥 Process Video", "📊 Analysis", "💬 Chat"])

# =========================================================
# TAB 1 — PROCESS VIDEO
# =========================================================
with tab1:
    st.header("📥 Process YouTube Video")

    url = st.text_input("Enter YouTube URL")

    if st.button("Start Processing"):
        if not url:
            st.warning("Please enter a YouTube URL.")
        else:
            progress_bar = st.progress(0)
            status = st.empty()
            info_box = st.empty()

            try:
                with st.spinner("Fetching video details..."):
                    with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
                        info = ydl.extract_info(url, download=False)
                        title = info.get("title", "Unknown Title")

                info_box.info(f"🎥 Processing Video: **{title}**")
                progress_bar.progress(10)

                status.info("🧠 Transcribing & Processing... This may take time.")
                with st.spinner("Processing video... ⏳"):
                    success = pipeline.process_video_in_batches(url)

                progress_bar.progress(90)

                if success:
                    progress_bar.progress(100)
                    st.success(f"""
                    ✅ **Processing completed for:** {title}

                    Next steps:
                    - Go to **📊 Analysis** tab for summary
                    - Go to **💬 Chat** tab to ask questions
                    """)
                else:
                    st.error("❌ Processing failed.")

            except Exception as e:
                st.error(f"Error: {e}")

# =========================================================
# TAB 2 — ANALYSIS
# =========================================================
with tab2:
    st.header("📊 Video Analysis")

    try:
        videos = [v for v in pipeline.db.get_all_videos() if v["status"] == "complete"]
    except Exception as e:
        st.error(f"Could not load videos: {e}")
        videos = []

    if not videos:
        st.warning("No videos processed yet.")
    else:
        video_titles = {v["title"]: v["video_id"] for v in videos}
        selected_title = st.selectbox("Select Video", list(video_titles.keys()), key="analysis_video")
        vid = video_titles[selected_title]

        col1, col2 = st.columns(2)

        with col1:
            if st.button("📝 Generate Summary"):
                with st.spinner("Generating summary..."):
                    video = pipeline.db.get_video(vid)
                    summary = pipeline._generate_summary(video["transcript"])
                st.success(summary)

        with col2:
            if st.button("📂 Show Metadata"):
                video = pipeline.db.get_video(vid)
                st.json(video)

# =========================================================
# TAB 3 — CHAT
# =========================================================
with tab3:
    st.header("💬 Ask Questions")

    try:
        videos = [v for v in pipeline.db.get_all_videos() if v["status"] == "complete"]
    except Exception as e:
        st.error(f"Could not load videos: {e}")
        videos = []

    if not videos:
        st.warning("Process a video first.")
    else:
        video_titles = {v["title"]: v["video_id"] for v in videos}
        selected_title = st.selectbox("Select Video for Chat", list(video_titles.keys()), key="chat_video")
        vid = video_titles[selected_title]

        if "last_video" not in st.session_state:
            st.session_state.last_video = vid

        if st.session_state.last_video != vid:
            st.session_state.messages = []
            st.session_state.last_video = vid

        if "messages" not in st.session_state:
            st.session_state.messages = []

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_input = st.chat_input("Ask something about the video...")

        if user_input:
            st.session_state.messages.append({
                "role": "user",
                "content": user_input
            })

            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                with st.spinner("Thinking... 🤖"):
                    try:
                        ctx = pipeline.retrieve_with_reranking(user_input, video_id=vid)

                        if ctx:
                            response = pipeline.generate_answer_with_citations(user_input, ctx)
                        else:
                            response = "No relevant context found."

                    except Exception as e:
                        response = f"Error while generating answer: {e}"

                    st.markdown(response)

            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })