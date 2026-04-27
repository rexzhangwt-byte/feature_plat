"""
模块六：模型算法选型配置模块 API
- 支持树模型、线性模型、深度学习、KNN、朴素贝叶斯等
- 支持各模型对应参数配置
- 支持参数范围配置（用于超参搜索）
"""
from flask import Blueprint, request, jsonify
from core.storage import list_items, get_item, save_item, delete_item, new_id

model_bp = Blueprint('model', __name__)

# ========== 模型定义库 ==========

MODEL_REGISTRY = {
    # 树模型
    'random_forest_cls': {
        'name': '随机森林（分类）',
        'category': '树模型',
        'task': 'classification',
        'class': 'sklearn.ensemble.RandomForestClassifier',
        'params': [
            {'key': 'n_estimators', 'label': '树的数量', 'type': 'int', 'default': 100, 'range': [10, 500]},
            {'key': 'max_depth', 'label': '最大深度', 'type': 'int_or_none', 'default': None, 'range': [2, 30]},
            {'key': 'min_samples_split', 'label': '最小分裂样本数', 'type': 'int', 'default': 2, 'range': [2, 20]},
            {'key': 'min_samples_leaf', 'label': '最小叶节点样本', 'type': 'int', 'default': 1, 'range': [1, 20]},
            {'key': 'max_features', 'label': '最大特征数', 'type': 'select', 'default': 'sqrt', 'options': ['sqrt', 'log2', 'None']},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'random_forest_reg': {
        'name': '随机森林（回归）',
        'category': '树模型',
        'task': 'regression',
        'class': 'sklearn.ensemble.RandomForestRegressor',
        'params': [
            {'key': 'n_estimators', 'label': '树的数量', 'type': 'int', 'default': 100, 'range': [10, 500]},
            {'key': 'max_depth', 'label': '最大深度', 'type': 'int_or_none', 'default': None, 'range': [2, 30]},
            {'key': 'min_samples_split', 'label': '最小分裂样本数', 'type': 'int', 'default': 2, 'range': [2, 20]},
            {'key': 'min_samples_leaf', 'label': '最小叶节点样本', 'type': 'int', 'default': 1, 'range': [1, 20]},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'gradient_boosting_cls': {
        'name': 'GBDT（分类）',
        'category': '树模型',
        'task': 'classification',
        'class': 'sklearn.ensemble.GradientBoostingClassifier',
        'params': [
            {'key': 'n_estimators', 'label': '迭代轮数', 'type': 'int', 'default': 100, 'range': [10, 500]},
            {'key': 'learning_rate', 'label': '学习率', 'type': 'float', 'default': 0.1, 'range': [0.001, 1.0]},
            {'key': 'max_depth', 'label': '最大深度', 'type': 'int', 'default': 3, 'range': [1, 15]},
            {'key': 'subsample', 'label': '子采样率', 'type': 'float', 'default': 1.0, 'range': [0.5, 1.0]},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'xgboost_cls': {
        'name': 'XGBoost（分类）',
        'category': '树模型',
        'task': 'classification',
        'class': 'xgboost.XGBClassifier',
        'params': [
            {'key': 'n_estimators', 'label': '迭代轮数', 'type': 'int', 'default': 100, 'range': [10, 1000]},
            {'key': 'learning_rate', 'label': '学习率', 'type': 'float', 'default': 0.1, 'range': [0.001, 1.0]},
            {'key': 'max_depth', 'label': '最大深度', 'type': 'int', 'default': 6, 'range': [1, 15]},
            {'key': 'subsample', 'label': '行采样率', 'type': 'float', 'default': 1.0, 'range': [0.5, 1.0]},
            {'key': 'colsample_bytree', 'label': '列采样率', 'type': 'float', 'default': 1.0, 'range': [0.3, 1.0]},
            {'key': 'reg_alpha', 'label': 'L1正则', 'type': 'float', 'default': 0.0, 'range': [0.0, 10.0]},
            {'key': 'reg_lambda', 'label': 'L2正则', 'type': 'float', 'default': 1.0, 'range': [0.0, 10.0]},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'lightgbm_cls': {
        'name': 'LightGBM（分类）',
        'category': '树模型',
        'task': 'classification',
        'class': 'lightgbm.LGBMClassifier',
        'params': [
            {'key': 'n_estimators', 'label': '迭代轮数', 'type': 'int', 'default': 100, 'range': [10, 1000]},
            {'key': 'learning_rate', 'label': '学习率', 'type': 'float', 'default': 0.1, 'range': [0.001, 1.0]},
            {'key': 'max_depth', 'label': '最大深度', 'type': 'int', 'default': -1, 'range': [-1, 15]},
            {'key': 'num_leaves', 'label': '叶节点数', 'type': 'int', 'default': 31, 'range': [10, 300]},
            {'key': 'subsample', 'label': '行采样率', 'type': 'float', 'default': 1.0, 'range': [0.5, 1.0]},
            {'key': 'colsample_bytree', 'label': '列采样率', 'type': 'float', 'default': 1.0, 'range': [0.3, 1.0]},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'decision_tree_cls': {
        'name': '决策树（分类）',
        'category': '树模型',
        'task': 'classification',
        'class': 'sklearn.tree.DecisionTreeClassifier',
        'params': [
            {'key': 'max_depth', 'label': '最大深度', 'type': 'int_or_none', 'default': None, 'range': [1, 20]},
            {'key': 'min_samples_split', 'label': '最小分裂样本数', 'type': 'int', 'default': 2, 'range': [2, 20]},
            {'key': 'criterion', 'label': '划分标准', 'type': 'select', 'default': 'gini', 'options': ['gini', 'entropy']},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    # 线性模型
    'logistic_regression': {
        'name': '逻辑回归',
        'category': '线性模型',
        'task': 'classification',
        'class': 'sklearn.linear_model.LogisticRegression',
        'params': [
            {'key': 'C', 'label': '正则化强度倒数', 'type': 'float', 'default': 1.0, 'range': [0.001, 100.0]},
            {'key': 'penalty', 'label': '正则化类型', 'type': 'select', 'default': 'l2', 'options': ['l1', 'l2', 'elasticnet', 'none']},
            {'key': 'solver', 'label': '求解器', 'type': 'select', 'default': 'lbfgs', 'options': ['lbfgs', 'liblinear', 'saga', 'sag']},
            {'key': 'max_iter', 'label': '最大迭代次数', 'type': 'int', 'default': 100, 'range': [50, 2000]},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'linear_regression': {
        'name': '线性回归',
        'category': '线性模型',
        'task': 'regression',
        'class': 'sklearn.linear_model.LinearRegression',
        'params': [
            {'key': 'fit_intercept', 'label': '拟合截距', 'type': 'bool', 'default': True},
        ]
    },
    'ridge': {
        'name': 'Ridge回归',
        'category': '线性模型',
        'task': 'regression',
        'class': 'sklearn.linear_model.Ridge',
        'params': [
            {'key': 'alpha', 'label': '正则化系数', 'type': 'float', 'default': 1.0, 'range': [0.0001, 1000.0]},
            {'key': 'max_iter', 'label': '最大迭代次数', 'type': 'int', 'default': 1000, 'range': [100, 10000]},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'lasso': {
        'name': 'Lasso回归',
        'category': '线性模型',
        'task': 'regression',
        'class': 'sklearn.linear_model.Lasso',
        'params': [
            {'key': 'alpha', 'label': '正则化系数', 'type': 'float', 'default': 1.0, 'range': [0.0001, 1000.0]},
            {'key': 'max_iter', 'label': '最大迭代次数', 'type': 'int', 'default': 1000, 'range': [100, 10000]},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'svm_cls': {
        'name': 'SVM（分类）',
        'category': '线性模型',
        'task': 'classification',
        'class': 'sklearn.svm.SVC',
        'params': [
            {'key': 'C', 'label': '惩罚参数', 'type': 'float', 'default': 1.0, 'range': [0.01, 100.0]},
            {'key': 'kernel', 'label': '核函数', 'type': 'select', 'default': 'rbf', 'options': ['linear', 'poly', 'rbf', 'sigmoid']},
            {'key': 'gamma', 'label': 'Gamma', 'type': 'select', 'default': 'scale', 'options': ['scale', 'auto']},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    # KNN
    'knn_cls': {
        'name': 'KNN（分类）',
        'category': 'KNN',
        'task': 'classification',
        'class': 'sklearn.neighbors.KNeighborsClassifier',
        'params': [
            {'key': 'n_neighbors', 'label': 'K值（邻居数）', 'type': 'int', 'default': 5, 'range': [1, 50]},
            {'key': 'weights', 'label': '权重', 'type': 'select', 'default': 'uniform', 'options': ['uniform', 'distance']},
            {'key': 'metric', 'label': '距离度量', 'type': 'select', 'default': 'minkowski', 'options': ['euclidean', 'manhattan', 'minkowski', 'cosine']},
            {'key': 'p', 'label': 'Minkowski p值', 'type': 'int', 'default': 2, 'range': [1, 5]},
        ]
    },
    'knn_reg': {
        'name': 'KNN（回归）',
        'category': 'KNN',
        'task': 'regression',
        'class': 'sklearn.neighbors.KNeighborsRegressor',
        'params': [
            {'key': 'n_neighbors', 'label': 'K值（邻居数）', 'type': 'int', 'default': 5, 'range': [1, 50]},
            {'key': 'weights', 'label': '权重', 'type': 'select', 'default': 'uniform', 'options': ['uniform', 'distance']},
            {'key': 'metric', 'label': '距离度量', 'type': 'select', 'default': 'minkowski', 'options': ['euclidean', 'manhattan', 'minkowski']},
        ]
    },
    # 朴素贝叶斯
    'naive_bayes_gaussian': {
        'name': '高斯朴素贝叶斯',
        'category': '朴素贝叶斯',
        'task': 'classification',
        'class': 'sklearn.naive_bayes.GaussianNB',
        'params': [
            {'key': 'var_smoothing', 'label': '方差平滑系数', 'type': 'float', 'default': 1e-9, 'range': [1e-12, 1.0]},
        ]
    },
    'naive_bayes_multinomial': {
        'name': '多项式朴素贝叶斯',
        'category': '朴素贝叶斯',
        'task': 'classification',
        'class': 'sklearn.naive_bayes.MultinomialNB',
        'params': [
            {'key': 'alpha', 'label': '拉普拉斯平滑系数', 'type': 'float', 'default': 1.0, 'range': [0.0, 10.0]},
        ]
    },
    # 聚类
    'kmeans': {
        'name': 'K-Means聚类',
        'category': '聚类',
        'task': 'clustering',
        'class': 'sklearn.cluster.KMeans',
        'params': [
            {'key': 'n_clusters', 'label': '聚类数K', 'type': 'int', 'default': 5, 'range': [2, 50]},
            {'key': 'max_iter', 'label': '最大迭代次数', 'type': 'int', 'default': 300, 'range': [50, 1000]},
            {'key': 'n_init', 'label': '初始化次数', 'type': 'int', 'default': 10, 'range': [1, 30]},
            {'key': 'init', 'label': '初始化方法', 'type': 'select', 'default': 'k-means++', 'options': ['k-means++', 'random']},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'dbscan': {
        'name': 'DBSCAN聚类',
        'category': '聚类',
        'task': 'clustering',
        'class': 'sklearn.cluster.DBSCAN',
        'params': [
            {'key': 'eps', 'label': '邻域半径eps', 'type': 'float', 'default': 0.5, 'range': [0.01, 10.0]},
            {'key': 'min_samples', 'label': '核心点最小样本数', 'type': 'int', 'default': 5, 'range': [2, 50]},
            {'key': 'metric', 'label': '距离度量', 'type': 'select', 'default': 'euclidean', 'options': ['euclidean', 'manhattan', 'cosine']},
        ]
    },
    'agglomerative': {
        'name': '层次聚类',
        'category': '聚类',
        'task': 'clustering',
        'class': 'sklearn.cluster.AgglomerativeClustering',
        'params': [
            {'key': 'n_clusters', 'label': '聚类数', 'type': 'int', 'default': 5, 'range': [2, 50]},
            {'key': 'linkage', 'label': '连接方式', 'type': 'select', 'default': 'ward', 'options': ['ward', 'complete', 'average', 'single']},
        ]
    },
    # MLP
    'mlp_cls': {
        'name': 'MLP神经网络（分类）',
        'category': '深度学习',
        'task': 'classification',
        'class': 'sklearn.neural_network.MLPClassifier',
        'params': [
            {'key': 'hidden_layer_sizes', 'label': '隐层结构(逗号分隔)', 'type': 'tuple', 'default': '100,50', 'range': None},
            {'key': 'activation', 'label': '激活函数', 'type': 'select', 'default': 'relu', 'options': ['relu', 'tanh', 'logistic']},
            {'key': 'learning_rate_init', 'label': '初始学习率', 'type': 'float', 'default': 0.001, 'range': [0.0001, 0.1]},
            {'key': 'max_iter', 'label': '最大迭代次数', 'type': 'int', 'default': 200, 'range': [50, 2000]},
            {'key': 'alpha', 'label': 'L2正则系数', 'type': 'float', 'default': 0.0001, 'range': [0.0, 1.0]},
            {'key': 'dropout', 'label': 'Dropout率（仅参考）', 'type': 'float', 'default': 0.0, 'range': [0.0, 0.9]},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'mlp_reg': {
        'name': 'MLP神经网络（回归）',
        'category': '深度学习',
        'task': 'regression',
        'class': 'sklearn.neural_network.MLPRegressor',
        'params': [
            {'key': 'hidden_layer_sizes', 'label': '隐层结构(逗号分隔)', 'type': 'tuple', 'default': '100,50', 'range': None},
            {'key': 'activation', 'label': '激活函数', 'type': 'select', 'default': 'relu', 'options': ['relu', 'tanh', 'logistic']},
            {'key': 'learning_rate_init', 'label': '初始学习率', 'type': 'float', 'default': 0.001, 'range': [0.0001, 0.1]},
            {'key': 'max_iter', 'label': '最大迭代次数', 'type': 'int', 'default': 200, 'range': [50, 2000]},
            {'key': 'alpha', 'label': 'L2正则系数', 'type': 'float', 'default': 0.0001, 'range': [0.0, 1.0]},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
}

@model_bp.route('/registry', methods=['GET'])
def get_registry():
    result = []
    for key, val in MODEL_REGISTRY.items():
        result.append({'key': key, **val})
    return jsonify({'code': 0, 'data': result})

@model_bp.route('/registry/<model_key>', methods=['GET'])
def get_model_info(model_key):
    info = MODEL_REGISTRY.get(model_key)
    if not info:
        return jsonify({'code': 1, 'msg': '模型不存在'})
    return jsonify({'code': 0, 'data': {'key': model_key, **info}})

@model_bp.route('/list', methods=['GET'])
def list_model_configs():
    return jsonify({'code': 0, 'data': list_items('model_configs')})

@model_bp.route('/<mid>', methods=['GET'])
def get_model_config(mid):
    item = get_item('model_configs', mid)
    if not item:
        return jsonify({'code': 1, 'msg': '模型配置不存在'})
    return jsonify({'code': 0, 'data': item})

@model_bp.route('/save', methods=['POST'])
def save_model_config():
    data = request.json
    name = data.get('name')
    model_key = data.get('model_key')
    if not name:
        return jsonify({'code': 1, 'msg': '请输入配置名称'})
    if model_key not in MODEL_REGISTRY:
        return jsonify({'code': 1, 'msg': f'模型 {model_key} 不存在'})
    item = {
        'id': data.get('id', new_id()),
        'name': name,
        'desc': data.get('desc', ''),
        'model_key': model_key,
        'model_name': MODEL_REGISTRY[model_key]['name'],
        'category': MODEL_REGISTRY[model_key]['category'],
        'task': MODEL_REGISTRY[model_key]['task'],
        'param_values': data.get('param_values', {}),
        'param_ranges': data.get('param_ranges', {}),  # 用于超参搜索的范围
    }
    saved = save_item('model_configs', item)
    return jsonify({'code': 0, 'data': saved, 'msg': '模型配置保存成功'})

@model_bp.route('/<mid>', methods=['DELETE'])
def delete_model_config(mid):
    delete_item('model_configs', mid)
    return jsonify({'code': 0, 'msg': '删除成功'})
