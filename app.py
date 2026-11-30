# メイン画面：app.py
import streamlit as st
from huggingface_hub import hf_hub_download, login
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pose import run_pose_game

hf_token = st.secrets["HUGGINGFACE_TOKEN"]
login(token=hf_token)


@st.cache_resource
def load_pose_landmarker(repo_id: str, filename: str):
    """Hugging Face Hub から pose_landmarker.task を取得して初期化する"""
    model_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        token=hf_token,
    )
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,  # 動画/カメラなら VIDEO や LIVE_STREAM に変更
    )
    return vision.PoseLandmarker.create_from_options(options)


MODEL_REPO = "325A1111/pose-model"
MODEL_FILE = "pose_landmarker.task"
landmarker = load_pose_landmarker(repo_id=MODEL_REPO, filename=MODEL_FILE)

st.title("アプリ")
with st.sidebar:
    select_box = st.selectbox("機能を選択してください", ("骨格推定", "チンチロ"))

if select_box == "骨格推定":
    run_pose_game()
elif select_box == "チンチロ":
    st.markdown("https://325a1111-stdemo325a1111-app-ndmrik.streamlit.app/")
