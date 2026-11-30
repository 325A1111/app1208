# メイン画面：app.py
import streamlit as st
from pose import run_pose_game
st.title("アプリ")

with st.sidebar:
    select_box = st.selectbox(
        "機能を選択してください",
        ("骨格推定", "チンチロ")
    )

if select_box == "骨格推定":
    run_pose_game();

if select_box =="チンチロ":
    st.markdown("https://325a1111-stdemo325a1111-app-ndmrik.streamlit.app/")