# 🔬 Python 特征挖掘平台 (Feature Mining Platform)

一个完整的端到端特征工程与模型训练平台，涵盖数据接入、特征计算、标签管理、特征选择、可视化、模型选型、参数寻优到结果归档的全流程。

## 🗂️ 项目结构

```
webapp/
├── backend/                    # Flask 后端
│   ├── app.py                  # 主入口
│   ├── api/
│   │   ├── dataset_api.py      # 模块一：数据集配置
│   │   ├── feature_api.py      # 模块二：特征计算配置
│   │   ├── label_api.py        # 模块三：标签集导入
│   │   ├── feature_select_api.py # 模块四：特征选择配置
│   │   ├── visualization_api.py  # 模块五：特征分布可视化
│   │   ├── model_api.py        # 模块五：模型算法选型
│   │   ├── search_api.py       # 模块六：迭代寻优配置
│   │   ├── pipeline_api.py     # 模块七：训练 Pipeline
│   │   └── result_api.py       # 模块八：结果归档评估
│   └── core/
│       └── storage.py          # JSON 文件持久化
└── frontend/                   # React + Vite 前端（待构建）
```

## 🚀 功能模块

| # | 模块 | 功能 |
|---|------|------|
| 1 | 数据集配置 | 本地文件上传（CSV/Excel/JSON/Parquet）、SSH 远端接入、结构可视化 |
| 2 | 特征计算配置 | 直接引用数据集、拖拽式画布特征计算（20+ 数学算子）、归档下载 |
| 3 | 标签集导入 | 分类/回归/聚类标签导入、标签分布可视化 |
| 4 | 特征选择配置 | 方差过滤、缺失率过滤、特征重要性权重配置 |
| 5 | 特征分布可视化 | 单列分布/箱线图/散点图/相关热力图 |
| 6 | 模型算法选型 | 树模型、线性模型、KNN、朴素贝叶斯、聚类、深度学习等 |
| 7 | 迭代寻优配置 | 网格搜索、随机搜索、贝叶斯搜索，支持参数范围定义 |
| 8 | 训练 Pipeline | 拖拽式六节点流水线、CPU/GPU 选择、自动收敛、迭代日志 |
| 9 | 结果归档评估 | 模型下载、特征重要性、混淆矩阵、ROC 曲线、聚类 PCA 可视化 |

## 🛠️ 安装与启动

### 环境要求
- Python 3.9+
- Node.js 18+（前端构建）

### 后端启动

```bash
pip install flask flask-cors flask-socketio pandas numpy scikit-learn \
            paramiko plotly scipy joblib bayesian-optimization xgboost lightgbm

cd backend
python app.py
# 服务运行在 http://localhost:5000
```

### 前端构建（可选）

```bash
cd frontend
npm install
npm run build
```

前端构建产物放入 `frontend/dist/`，Flask 会自动托管静态文件。

## 📡 API 概览

| 模块 | 前缀 | 主要接口 |
|------|------|---------|
| 数据集 | `/api/dataset` | `GET /list` `POST /upload` `POST /ssh/connect` `GET /:id/preview` |
| 特征计算 | `/api/feature` | `GET /list` `POST /save` `POST /compute` `GET /:id/download` `GET /ops` |
| 标签集 | `/api/label` | `GET /list` `POST /upload` `GET /:id/distribution` |
| 特征选择 | `/api/feature-select` | `GET /list` `POST /save` `POST /:id/apply` |
| 可视化 | `/api/visualization` | `POST /distribution` `POST /correlation` `POST /scatter` |
| 模型配置 | `/api/model` | `GET /registry` `GET /list` `POST /save` |
| 寻优配置 | `/api/search` | `GET /registry` `GET /list` `POST /save` |
| Pipeline | `/api/pipeline` | `GET /list` `POST /save` `POST /:id/run` `GET /:id/iterations` |
| 结果归档 | `/api/result` | `GET /list` `GET /:id/summary` `GET /:id/feature_importance` `GET /:id/cluster_viz` |

## 🧮 支持的数学算子

| 类别 | 算子 |
|------|------|
| 基础运算 | 加、减、乘、除 |
| 统计汇聚 | 均值、中位数、标准差、最大值、最小值、累加 |
| 数学变换 | 绝对值、对数、平方根、平方 |
| 归一化 | MinMax 归一化、Z-Score 标准化、分位排名 |
| 时序特征 | 滞后、差分、滚动均值、滚动标准差、累计求和 |

## 🤖 支持的模型

| 类别 | 模型 |
|------|------|
| 树模型 | 随机森林（分类/回归）、GBDT、XGBoost、LightGBM、决策树 |
| 线性模型 | 逻辑回归、线性回归、Ridge、Lasso、ElasticNet、SVM |
| 邻近模型 | KNN（分类/回归） |
| 概率模型 | 高斯朴素贝叶斯、多项式朴素贝叶斯 |
| 聚类算法 | K-Means、DBSCAN、层次聚类 |

## 🔍 支持的参数搜索方法

- **网格搜索**：穷举所有参数组合，无反馈
- **随机搜索**：随机采样，无反馈，适合大参数空间
- **贝叶斯搜索**：基于历史结果引导搜索，高效试参

## 📊 WebSocket 事件

训练过程通过 SocketIO 实时推送：

| 事件 | 说明 |
|------|------|
| `pipeline_iteration` | 每轮迭代结果（参数、得分、收敛原因） |
| `pipeline_done` | 训练完成 |
| `pipeline_failed` | 训练失败 |

## 📄 License

MIT
