"""A small Streamlit app for cat and dog breed recognition."""

import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "pet_breed_classifier.keras"
LABELS_PATH = ROOT / "models" / "class_names.json"
METRICS_PATH = ROOT / "reports" / "metrics.json"
IMAGE_SIZE = (224, 224)

st.set_page_config(
    page_title="PawLens · 猫狗品种识别",
    page_icon="🐾",
    layout="centered",
)

CAT_BREEDS = {
    "abyssinian",
    "bengal",
    "birman",
    "bombay",
    "britishshorthair",
    "egyptianmau",
    "mainecoon",
    "persian",
    "ragdoll",
    "russianblue",
    "siamese",
    "sphynx",
}


def normalize_breed_name(name: str) -> str:
    """Normalize a dataset label before looking up the animal family."""
    return "".join(character for character in name.lower() if character.isalnum())


def display_breed_name(name: str) -> str:
    """Turn dataset labels such as american_bulldog into a readable name."""
    return name.replace("_", " ").title()


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def show_training_instructions() -> None:
    st.warning("还没有找到训练好的模型。请先在项目目录运行以下命令：")
    st.code("python train.py\nstreamlit run app.py", language="bash")
    st.stop()


st.title("🐾 PawLens 猫狗品种识别")
st.write(
    "上传一张猫或狗的照片，查看模型猜测的品种。"
    "本项目用于学习图像分类，预测结果不等同于专业鉴定。"
)
if not MODEL_PATH.exists() or not LABELS_PATH.exists():
    show_training_instructions()

with LABELS_PATH.open("r", encoding="utf-8") as file:
    class_names = json.load(file)

model = load_model()
st.info(
    f"当前模型包含 {len(class_names)} 个已训练品种。未收录的品种也会被归到某个已有类别，"
    "模型分数较高也不代表结果一定正确。"
)

uploaded_file = st.file_uploader(
    "选择一张清晰的猫或狗照片",
    type=["jpg", "jpeg", "png", "webp"],
    help="建议一次上传一只宠物、主体清楚的照片。",
)

if uploaded_file is None:
    st.info("支持 JPG、PNG 和 WebP 图片。上传后会显示前三个品种猜测。")
else:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("图片无法读取，请换一张有效的图片再试。")
        st.stop()

    preview_column, result_column = st.columns([1, 1])

    with preview_column:
        st.image(image, caption="上传的照片", use_container_width=True)

    resized = image.resize(IMAGE_SIZE)
    image_array = np.asarray(resized, dtype=np.float32)
    image_batch = np.expand_dims(image_array, axis=0)
    probabilities = model.predict(image_batch, verbose=0)[0]
    top_indices = np.argsort(probabilities)[::-1][:3]

    best_index = int(top_indices[0])
    best_name = class_names[best_index]
    best_probability = float(probabilities[best_index])
    animal_type = "猫" if normalize_breed_name(best_name) in CAT_BREEDS else "狗"

    with result_column:
        st.subheader("识别结果")
        st.metric("模型猜测", f"{animal_type} · {display_breed_name(best_name)}")
        st.caption(f"模型分数：{best_probability:.1%}")
        st.caption(
            f"这是模型在 {len(class_names)} 个候选品种中的相对分数，"
            "不代表预测正确的概率。"
        )

        if best_probability < 0.45:
            st.warning("模型对当前猜测不确定。照片背景、姿势或品种差异都可能影响结果。")

    st.markdown("#### 其他可能")
    for rank, index in enumerate(top_indices, start=1):
        breed_name = class_names[int(index)]
        probability = float(probabilities[int(index)])
        label_type = "猫" if normalize_breed_name(breed_name) in CAT_BREEDS else "狗"
        st.write(
            f"{rank}. {label_type} · {display_breed_name(breed_name)}"
            f" — {probability:.1%}"
        )
        st.progress(int(round(probability * 100)))

with st.expander("模型与数据说明"):
    st.write(
        f"模型基于训练数据中的 {len(class_names)} 个品种进行分类。"
        "测试集表现可在模型训练完成后查看。"
    )
    st.caption(
        "模型只会在已知品种中给出猜测。混种、遮挡、多人多宠物或"
        "与训练图片差异较大的照片可能导致误判。"
    )

    if METRICS_PATH.exists():
        with METRICS_PATH.open("r", encoding="utf-8") as file:
            metrics = json.load(file)
        st.metric("测试集准确率", f"{metrics['test_accuracy']:.1%}")
        evaluated = metrics.get("evaluated_test_examples")
        expected = metrics.get("expected_test_examples")
        if evaluated is not None and expected is not None:
            if not metrics.get("evaluation_complete", True):
                st.warning(
                    f"测试集评估未完整结束：读取了 {evaluated}/{expected} 张图片。"
                    "准确率仅供参考，请检查本机数据集缓存。"
                )
            else:
                st.caption(f"本次评估使用全部 {evaluated}/{expected} 张测试图片。")
        st.caption("详细分类报告和混淆矩阵保存在 reports 文件夹中。")
