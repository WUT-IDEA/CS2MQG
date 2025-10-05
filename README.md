# 强化关键实体感知的多跳问题生成方法
# A Multi-hop Question Generation Approach with Enhanced Key Entity Awareness

基于图注意力网络的反事实文本生成系统，用于生成高质量的反事实样本，通过ArcCSE对比学习增强MQG对关键实体的识别感知，提高生成问题的质量。

## 代码文件说明

### 反事实生成模块
- `counterfactual_generator.py`: 反事实生成器的主逻辑，包含实体替换、属性修改和相似度计算
- `gat_entity.py`: 使用图注意力网络分析每个样本的上下文，识别关键实体和中心节点
- `entity_extractor.py`: 基于spaCy的实体提取模块，从文本中识别命名实体
- `layers.py`: 图注意力网络(GAT)的层实现
- `models.py`: GAT模型的定义和配置

### 对比学习模块
- `ArcCSE.py`: ArcCSE对比学习框架

### 数据处理
- `dataset.py`: 模型的数据集预处理
