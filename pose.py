import os
import json
import math
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import mediapipe as mp
from PIL import Image

VIS_THRESHOLD = 0.2  # 写っているとみなす信頼度のしきい値

def is_visible(lm):
    """ランドマークが画面内にあり、かつ十分な信頼度で検出されているか判定"""
    vis = getattr(lm, "visibility", 1.0) if not isinstance(lm, dict) else lm.get("visibility", 1.0)
    x = lm.x if not isinstance(lm, dict) else lm["x"]
    y = lm.y if not isinstance(lm, dict) else lm["y"]
    return (vis >= VIS_THRESHOLD) and (0.0 <= x <= 1.0) and (0.0 <= y <= 1.0)

def calculate_angle(a, b, c):
    """3点（a, b, c）から関節bの角度（0〜180度）を計算する。1つでも見切れていたらNoneを返す"""
    if not (is_visible(a) and is_visible(b) and is_visible(c)):
        return None

    a_pt = np.array([a.x, a.y])
    b_pt = np.array([b.x, b.y])
    c_pt = np.array([c.x, c.y])

    radians = np.arctan2(c_pt[1] - b_pt[1], c_pt[0] - b_pt[0]) - np.arctan2(a_pt[1] - b_pt[1], a_pt[0] - b_pt[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return float(angle)

def get_pose_angles(landmarks):
    """MediaPipeのランドマークから、画面に写っている主要8関節の角度のみ抽出する"""
    raw_angles = {
        "left_elbow": calculate_angle(landmarks[11], landmarks[13], landmarks[15]),
        "right_elbow": calculate_angle(landmarks[12], landmarks[14], landmarks[16]),
        "left_shoulder": calculate_angle(landmarks[23], landmarks[11], landmarks[13]),
        "right_shoulder": calculate_angle(landmarks[24], landmarks[12], landmarks[14]),
        "left_knee": calculate_angle(landmarks[23], landmarks[25], landmarks[27]),
        "right_knee": calculate_angle(landmarks[24], landmarks[26], landmarks[28]),
        "left_hip": calculate_angle(landmarks[11], landmarks[23], landmarks[25]),
        "right_hip": calculate_angle(landmarks[12], landmarks[24], landmarks[26]),
    }
    return {k: v for k, v in raw_angles.items() if v is not None}

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), # 上半身
    (11, 23), (12, 24), (23, 24),                     # 体幹
    (23, 25), (25, 27), (24, 26), (26, 28)            # 下半身
]


def draw_skeleton_from_landmarks(landmarks, size=400):
    """JSONのランドマークから棒人間を描画する"""

    canvas = np.zeros((size, size, 3), dtype=np.uint8)

    # 描画対象の関節
    joint_indices = [
        11, 12, 13, 14, 15, 16,
        23, 24, 25, 26, 27, 28
    ]

    # 描画対象の関節だけ抽出
    visible_lms = {
        idx: landmarks[idx]
        for idx in joint_indices
        if idx < len(landmarks) and is_visible(landmarks[idx])
    }

    if not visible_lms:
        st.warning("描画できる関節がありません。")
        return canvas

    # 座標を取得
    xs = [lm["x"] for lm in visible_lms.values()]
    ys = [lm["y"] for lm in visible_lms.values()]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    # 骨格全体が収まるように拡大率を計算
    w = max(max_x - min_x, 0.01)
    h = max(max_y - min_y, 0.01)

    scale = (size * 0.75) / max(w, h)

    # 中央に配置
    offset_x = (size - w * scale) / 2
    offset_y = (size - h * scale) / 2

    # 座標変換
    points = {}

    for idx, lm in visible_lms.items():
        px = int((lm["x"] - min_x) * scale + offset_x)
        py = int((lm["y"] - min_y) * scale + offset_y)

        points[idx] = (px, py)

    # 骨格の線を描画
    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx in points and end_idx in points:
            cv2.line(
                canvas,
                points[start_idx],
                points[end_idx],
                (255, 255, 255),
                3
            )

    # 関節を描画
    for idx, point in points.items():
        cv2.circle(
            canvas,
            point,
            6,
            (0, 100, 255),
            -1
        )

    return canvas


def render_timer_shutter_button(seconds=5):
    """5秒カウントダウン後にStreamlitのカメラ撮影ボタンを自動クリックするHTML/JSコンポーネント"""
    html_code = f"""
    <div style="font-family: sans-serif; margin-bottom: 8px;">
        <button id="timer-btn" onclick="startCountdown()" style="
            background-color: #ff4b4b;
            color: white;
            border: none;
            padding: 10px 18px;
            border-radius: 8px;
            font-size: 16px;
            font-weight: bold;
            cursor: pointer;
            width: 100%;
        ">⏱️ {seconds}秒後に自動シャッター</button>
        <div id="countdown-text" style="
            margin-top: 8px;
            font-size: 20px;
            font-weight: bold;
            color: #ff4b4b;
            text-align: center;
        "></div>
    </div>
    <script>
    let timerId = null;
    function startCountdown() {{
        if (timerId) clearInterval(timerId);
        let remaining = {seconds};
        const btn = document.getElementById("timer-btn");
        const txt = document.getElementById("countdown-text");
        btn.disabled = true;
        btn.style.opacity = "0.6";
        txt.innerText = "撮影まであと " + remaining + " 秒！ポーズをとって！";

        timerId = setInterval(() => {{
            remaining -= 1;
            if (remaining > 0) {{
                txt.innerText = "撮影まであと " + remaining + " 秒！";
            }} else {{
                clearInterval(timerId);
                timerId = null;
                txt.innerText = "📸 パシャッ！";
                btn.disabled = false;
                btn.style.opacity = "1.0";

                // 親画面(Streamlit)のTake Photoボタンを探してクリック
                const parentDoc = window.parent.document;
                const buttons = parentDoc.querySelectorAll('div[data-testid="stCameraInput"] button');
                for (const b of buttons) {{
                    if (b.innerText.includes("Take Photo") || b.innerText.includes("撮影")) {{
                        b.click();
                        break;
                    }}
                }}
            }}
        }}, 1000);
    }}
    </script>
    """
    components.html(html_code, height=85)

def run_pose_game(landmarker):
    st.header("ポーズコピーゲーム")

    if not os.path.exists("poses.json"):
        st.error("poses.json が見つかりません。")
        return

    with open("poses.json", "r", encoding="utf-8") as f:
        master_poses = json.load(f)

    if not master_poses:
        st.warning("poses.json にお題データが入っていません。")
        return

    joint_labels = {
        "right_elbow": "右肘", "left_elbow": "左肘",
        "right_shoulder": "右肩", "left_shoulder": "左肩",
        "right_knee": "右膝", "left_knee": "左膝",
        "right_hip": "右腰", "left_hip": "左腰",
    }

    pose_names = list(master_poses.keys())
    selected_pose = st.selectbox("お題を選んでください", pose_names)
    pose_data = master_poses[selected_pose]
    target_angles = pose_data["angles"]

    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("お題の骨格")

        skeleton_img = draw_skeleton_from_landmarks(
            pose_data["landmarks"]
        )
                skeleton_img = draw_skeleton_from_landmarks(
            pose_data["landmarks"]
        )

        # OpenCV形式からPIL形式に変換
        skeleton_rgb = cv2.cvtColor(
            skeleton_img,
            cv2.COLOR_BGR2RGB
        )

        skeleton_pil = Image.fromarray(skeleton_rgb)

        # 画像を表示
        st.image(
            skeleton_pil,
            caption="お題の骨格",
            use_container_width=True
        )

        visible_names = [
            joint_labels.get(k, k)
            for k in target_angles.keys()
        ]

        st.caption(
            f"採点対象（写っている部位）: {', '.join(visible_names)}"
        )

        visible_names = [joint_labels.get(k, k) for k in target_angles.keys()]
        st.caption(f"採点対象（写っている部位）: {', '.join(visible_names)}")

    with col2:
        st.subheader("あなたのポーズを撮影")
        render_timer_shutter_button(5)
        camera_photo = st.camera_input("お題と同じポーズをとってシャッターを押してください")

    if camera_photo is not None:
        pil_img = Image.open(camera_photo).convert("RGB")
        img_np = np.array(pil_img)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_np)
        result = landmarker.detect(mp_image)

        if not result.pose_landmarks:
            st.error("⚠️ 人物の骨格が検出できませんでした。もう一度撮影してください！")
        else:
            user_angles = get_pose_angles(result.pose_landmarks[0])

            joint_scores = []
            details = []
            for key, target_val in target_angles.items():
                if key not in user_angles:
                    details.append({
                        "部位": joint_labels.get(key, key),
                        "お題角度": f"{target_val:.1f}°",
                        "あなた": "見切れ（未検出）",
                        "誤差": "-",
                        "一致度": "0%"
                    })
                    joint_scores.append(0.0)
                    continue

                user_val = user_angles[key]
                diff = abs(target_val - user_val)
                score = max(0.0, 100.0 - (diff / 45.0) * 100.0)
                joint_scores.append(score)
                details.append({
                    "部位": joint_labels.get(key, key),
                    "お題角度": f"{target_val:.1f}°",
                    "あなた": f"{user_val:.1f}°",
                    "誤差": f"{diff:.1f}°",
                    "一致度": f"{score:.0f}%"
                })

            total_score = int(round(np.mean(joint_scores))) if joint_scores else 0
            st.divider()
            st.subheader(f"あなたのスコア: {total_score} 点 / 100 点")

            if total_score >= 85:
                st.success("完璧です！プロ並みのシンクロ率！")
                st.balloons()
            elif total_score >= 60:
                st.info("いい感じです！あと少し微調整すれば高得点が狙えます。")
            else:
                st.warning("もう少し！下の表を見てズレている関節を意識してみましょう。")

            st.table(details)
