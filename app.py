# メイン画面：app.py
import streamlit as st
from pose import run_pose_game
from huggingface_hub import hf_hub_download,login

hf_token = st.secrets["HUGGINGFACE_TOKEN"]
login(token=hf_token)
@st. cache_resource
def load_yolo_model(repo_id: str, filename: str) -> YOLO:

YOLO モデルを Hugging Face からダウンロードして読み込む関数。
@st.cache_resource を付けることで、
「一度ダウンロード·初期化したモデル」をキャッシュし、以降は再利用します。

Args:
repo_id (str):"325A1111/pose-model"
filename(str):"pose_landmarker.task"

Returns:
YOLO:初期化済みの YOLO モデルオブジェクト

# モデルファイルを認証付きでダウンロード
model_path = hf_hub_download(
    repo_id=repo_id,
    filename=filename,
    token=hf_token
)

# YOLO モデルを初期化
model = YOLO(model_path)
return model

# 3.実際にモデルをロード(初回だけダウンロード/初期化される)

MODEL_REPO = "325A1111/pose-model"
MODEL_FILE = "pose_landmarker.task"

model = load_yolo_model(repo_id=MODEL_REPO, filename=MODEL_FILE)

# 4. streamlitアプリの中身

#~自分のリポジトリに書き換えてください
    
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
