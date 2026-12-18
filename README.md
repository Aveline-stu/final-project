# NumPy复现 OpenCLIP (ViT‑B/32)
> 课程实验项目：不使用PyTorch/TensorFlow，仅依靠NumPy手动实现OpenCLIP推理。
实现图像编码器ViT、文本Transformer编码器、多头自注意力、图文相似度、双向对比损失，支持图文检索Demo。

##  项目介绍
CLIP (Contrastive Language‑Image Pre‑training) 实现图像与文本的跨模态对齐。
本项目完全基于numpy完成前向推理，加载OpenCLIP预导出npz权重，完成：
1. ViT图像编码器：Patch分块、CLS token、多头注意力、Transformer块
2. 文本编码器：BPE分词、词嵌入、**因果自注意力**、EOT结束符池化
3. 图文相似度矩阵计算
4. CLIP双向对比损失函数
5. 交互式图文检索Demo

> 本项目仅实现推理，**不包含训练逻辑**，加载已经训练好的OpenCLIP ViT‑B/32权重。

## 项目文件结构
clip-numpy-implement
├── openclip.npz # OpenCLIP 导出预训练权重（需自行准备）
├── test.py # 自动化单元测试脚本，校验每一个 TODO 步骤
├── clip.py # CLIP 主类，相似度、对比损失实现
├── image_encoder.py # ViT 图像编码器，多头注意力、TransformerBlock
├── text_encoder.py # 文本 Transformer 编码器
├── preprocess_image.py # 图像预处理
├── preprocess_text.py # BPE 文本分词预处理
└── README.md

## 🛠️环境依赖
Python >= 3.9
```bash
pip install numpy

快速运行
将预训练权重文件 openclip.npz 放在项目根目录
执行单元测试，验证所有 TODO 代码是否实现正确

python test.py

全部通过后，会直接进入交互式检索终端：
输入文字描述：检索库内最匹配图片
粘贴图片路径：检索匹配文本描述
输入q退出程序
