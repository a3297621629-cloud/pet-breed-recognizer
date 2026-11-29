# PawLens：猫狗品种识别

一个基于 TensorFlow 和 MobileNetV2 迁移学习的猫狗品种识别小应用。上传一张宠物照片后，应用会显示猫/狗类别、最可能的品种和前三个预测。当前发布模型包含 Oxford-IIIT Pet 的 37 个品种，以及金毛寻回犬和边境牧羊犬，共 39 类。模型分数表示模型在已知品种中的相对倾向，不等于预测正确的概率。

这个项目用于图像分类学习和演示。模型只会从已知的 39 个类别中给出猜测；未收录的品种也可能被分到某个已有类别。模型分数不是校准后的正确概率，也不能代替专业品种鉴定。

## 快速运行已训练模型

仓库包含训练好的 39 类模型和类别名称文件。克隆项目并安装依赖后，可以直接启动网页，不需要先训练：

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

首次安装 TensorFlow 等依赖需要网络连接和额外磁盘空间。启动后，在终端显示的本机地址打开浏览器即可使用。

## 功能

- 使用 Oxford-IIIT Pet 数据集训练猫狗品种分类模型
- 先训练分类头，再以较小学习率微调 MobileNetV2 的后段
- 用训练集的一部分进行验证，官方测试集用于最终评估
- 显示测试集准确率、分类报告、训练曲线和混淆矩阵
- 用 Streamlit 上传图片并展示前三个品种猜测
- 对低置信度结果给出提示

## 技术

- Python
- TensorFlow / Keras
- MobileNetV2 迁移学习
- TensorFlow Datasets
- Streamlit

## 环境准备

推荐安装 Python 3.12.10 的 Windows 64 位安装程序。TensorFlow 的安装说明列出的受支持范围包含 Python 3.12。
安装后，在项目目录中运行：

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

首次训练会通过 TensorFlow Datasets 下载 Oxford-IIIT Pet 数据（约 774 MiB）和 MobileNetV2 预训练权重。需要网络连接，安装 TensorFlow 等依赖还需要额外磁盘空间；CPU 可以训练，但速度取决于电脑性能。训练分为分类头训练和微调两个阶段，验证集准确率不一定能代表新照片上的表现。测试集里若有损坏记录，评估会停止并报告已评估图片数，避免把不完整结果误报成完整测试结果。

## 添加自定义品种

在项目根目录创建 `custom_data` 文件夹，并按下面的结构放置图片。图片必须直接放在对应品种文件夹内：

    custom_data/
        border_collie/
            photo_001.jpg
            photo_002.jpg
        golden_retriever/
            photo_001.jpg
            photo_002.jpg

文件夹名称就是新类别名称，可使用小写英文和下划线。`CUSTOM_IMAGE_SOURCES.csv` 中的 `split_group` 用来按图片来源分组；同一作者或来源组的图片会全部进入训练、验证或测试中的同一个集合，避免来源相同的照片跨集合泄漏。新图片请在该表里记录来源、作者、许可和 `split_group`；同一只犬或同一来源的照片应填写相同的 `split_group`。未登记的图片会按单张图片作为一个组。每个类别至少放 10 张图片才能开始；建议尽量准备更多不同犬只的照片，并包含不同姿势、角度、光线和背景。避免重复图片或同一张图片的副本。

放好图片后，在项目目录运行 `python train.py`。脚本会把新图片与 Oxford-IIIT Pet 的数据一起训练，并自动更新类别名称。增加新类别时要重新训练分类模型，不要使用 `--continue-training`；如果已有 37 类模型且备份尚不存在，原模型会保留为 `models/pet_breed_classifier_37_class_backup.keras`。训练后重新启动 Streamlit 应用即可使用新模型。仓库内附带的当前 39 类模型可直接使用；如果自行重新训练，生成的模型文件也会被 Git 纳入版本控制。

`custom_data` 图片目录已加入 `.gitignore`，不会随项目推送到 GitHub。仓库包含使用这些图片训练出的模型权重，但不包含原始自定义图片。来源、作者和许可记录见 `CUSTOM_IMAGE_SOURCES.csv`；公开发布前请确认数据集及图片许可允许相应使用，并保留所需署名信息。

本项目自定义图片的来源、作者、许可和数据划分组记录见 `CUSTOM_IMAGE_SOURCES.csv`。新增的金毛和边境牧羊犬示例图片取自 Wikimedia Commons；图片文件保存在本地且已加入 `.gitignore`，来源表保留了逐图归属信息。

## 训练模型

    python train.py

只评估已保存的模型，不重复训练：

    python train.py --evaluate-only

从已保存的模型继续微调：

    python train.py --continue-training

训练结束后会生成：

- models/pet_breed_classifier.keras：训练好的模型
- models/class_names.json：模型输出类别顺序
- reports/metrics.json：测试集准确率、评估图片数量和分类报告
- reports/training_curves.png：训练与验证曲线
- reports/confusion_matrix.png：测试集混淆矩阵

当前模型 `models/pet_breed_classifier.keras` 会随仓库发布，便于克隆后直接运行。训练缓存、虚拟环境、自定义图片和旧模型备份不会上传。发布时请保留数据集来源、图片许可和测试结果说明。

## 启动应用

    streamlit run app.py

浏览器打开 Streamlit 显示的本地地址，上传一张清晰的猫或狗照片即可识别。

## 数据集与引用

本项目使用 Oxford-IIIT Pet 数据集。数据集包含 37 个品种、7,349 张图片，每类约 200 张；官方划分包含 3,680 张训练图片和 3,669 张测试图片。

- 官方页面：https://www.robots.ox.ac.uk/~vgg/data/pets/
- TensorFlow Datasets 页面：https://www.tensorflow.org/datasets/catalog/oxford_iiit_pet
- 论文：Parkhi, O. M. et al. “Cats and Dogs.” IEEE Conference on Computer Vision and Pattern Recognition, 2012.

官方页面说明，数据集采用 Creative Commons Attribution-ShareAlike 4.0 International License，图片版权仍归原始图片所有者。仓库不包含原始图片；使用或再发布图片时，请遵守数据集许可并保留来源说明。

## 项目结构

    app.py          图片识别界面
    train.py        数据加载、模型训练和测试集评估
    requirements.txt
    models/         训练后生成的模型和类别名称
    reports/        训练曲线、测试指标和混淆矩阵
    custom_data/    可选的自定义品种训练图片（本地保存，不推送到 GitHub）

## 后续可以增加

- 展示品种简介和外观特征
- 加入 Grad-CAM 热力图，查看模型关注的图片区域
- 比较自建 CNN 与 MobileNetV2 的效果
- 加入摄像头拍照识别
