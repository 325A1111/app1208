
# メイン画面：app.py
import streamlit as st
from huggingface_hub import hf_hub_download
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from pose import run_pose_game


# Hugging Faceの設定
MODEL_REPO = "325A1111/pose-model"
MODEL_FILE = "pose_landmarker.task"

# Hugging Faceのトークン（Publicリポジトリなら省略可能）
hf_token = st.secrets.get("HUGGINGFACE_TOKEN", None)


@st.cache_resource
def load_pose_landmarker(repo_id: str, filename: str, token=None):
    """Hugging Faceからモデルを取得してMediaPipeを初期化する"""

    model_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        token=token,
    )

    base_options = python.BaseOptions(
        model_asset_path=model_path
    )

    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
    )

    landmarker = vision.PoseLandmarker.create_from_options(options)

    return landmarker


# MediaPipeモデルの読み込み
try:
    landmarker = load_pose_landmarker(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE,
        token=hf_token,
    )
except Exception as e:
    st.error(f"モデルの読み込みに失敗しました: {e}")
    st.stop()


# メイン画面
st.title("アプリ")

with st.sidebar:
    select_box = st.selectbox(
        "機能を選択してください",
        ("骨格推定", "チンチロ")
    )


if select_box == "骨格推定":
    run_pose_game(landmarker)

elif select_box == "チンチロ":
    st.markdown(
        "[チンチロはこちら](https://325a1111-stdemo325a1111-app-ndmrik.streamlit.app/)"
    )
