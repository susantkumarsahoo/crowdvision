"""Streamlit dashboard for CrowdVision.

Run:  streamlit run dashboard/app.py
Expects the FastAPI backend running at API_URL (default http://localhost:8000).
"""
import time
import requests
import streamlit as st
import pandas as pd

API_URL = st.sidebar.text_input("API URL", "http://localhost:8000")

st.set_page_config(page_title="CrowdVision Dashboard", layout="wide")
st.title("🧭 CrowdVision — Live Crowd Monitoring")

with st.sidebar:
    st.header("Stream Control")
    mode = st.radio("Source type", ["Live camera", "Upload stored video"])

    source = "0"
    if mode == "Live camera":
        source = st.text_input("Camera source (0=webcam, or RTSP/HTTP URL)", "0")
    else:
        uploaded = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov", "mkv"])
        if uploaded is not None:
            files = {"file": (uploaded.name, uploaded.getvalue())}
            r = requests.post(f"{API_URL}/upload", files=files)
            if r.ok:
                source = r.json()["path"]
                st.success(f"Uploaded → {source}")
            else:
                st.error("Upload failed")

    if st.button("▶ Start"):
        r = requests.post(f"{API_URL}/start", json={"source": source})
        st.write(r.json())
    if st.button("⏹ Stop"):
        r = requests.post(f"{API_URL}/stop")
        st.write(r.json())
    refresh = st.slider("Refresh interval (s)", 0.5, 5.0, 1.0)

col1, col2 = st.columns([2, 1])
img_slot = col1.empty()
metrics_slot = col2.empty()
zone_slot = st.empty()
history_slot = st.empty()

if "history" not in st.session_state:
    st.session_state.history = []

placeholder = st.empty()
run = st.toggle("Live updating", value=True)

while run:
    try:
        img_slot.image(f"{API_URL}/stream", caption="Live annotated feed")
        resp = requests.get(f"{API_URL}/count", timeout=2)
        if resp.ok:
            meta = resp.json()
            with metrics_slot.container():
                c1, c2, c3 = st.columns(3)
                c1.metric("Current Count", meta.get("count", 0))
                c2.metric("Avg Count", meta.get("avg_count", 0))
                c3.metric("FPS", meta.get("fps", 0))
                st.caption(f"Detection mode: **{meta.get('mode')}**")

            zones = meta.get("zones", {})
            if zones:
                df_zones = pd.DataFrame(zones).T
                zone_slot.dataframe(df_zones, use_container_width=True)

            st.session_state.history.append(meta.get("count", 0))
            st.session_state.history = st.session_state.history[-200:]
            history_slot.line_chart(st.session_state.history)
    except Exception as e:
        st.warning(f"Waiting for backend... ({e})")
    time.sleep(refresh)
    st.rerun()
