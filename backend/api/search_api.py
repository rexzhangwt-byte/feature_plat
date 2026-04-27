"""
模块七：模型迭代寻优方法配置模块 API
- 朴素网格/随机搜索（无反馈）
- 贝叶斯搜索（有反馈）
- 支持并行训练
"""
from flask import Blueprint, request, jsonify
from core.storage import list_items, get_item, save_item, delete_item, new_id

search_bp = Blueprint('search', __name__)

SEARCH_REGISTRY = {
    'grid_search': {
        'name': '网格搜索 (Grid Search)',
        'category': '朴素搜索',
        'desc': '穷举所有参数组合，无反馈，适合参数空间较小时使用',
        'params': [
            {'key': 'cv', 'label': '交叉验证折数', 'type': 'int', 'default': 5, 'range': [2, 10]},
            {'key': 'n_jobs', 'label': '并行进程数(-1=全部)', 'type': 'int', 'default': -1, 'range': [-1, 16]},
            {'key': 'scoring', 'label': '评分指标', 'type': 'select', 'default': 'auto',
             'options': ['auto', 'accuracy', 'f1', 'roc_auc', 'r2', 'neg_mean_squared_error',
                         'neg_mean_absolute_error', 'silhouette']},
            {'key': 'verbose', 'label': '输出详情级别', 'type': 'int', 'default': 1, 'range': [0, 3]},
        ]
    },
    'random_search': {
        'name': '随机搜索 (Random Search)',
        'category': '朴素搜索',
        'desc': '随机采样参数组合，无反馈，适合参数空间较大时快速探索',
        'params': [
            {'key': 'n_iter', 'label': '随机采样次数', 'type': 'int', 'default': 30, 'range': [5, 500]},
            {'key': 'cv', 'label': '交叉验证折数', 'type': 'int', 'default': 5, 'range': [2, 10]},
            {'key': 'n_jobs', 'label': '并行进程数(-1=全部)', 'type': 'int', 'default': -1, 'range': [-1, 16]},
            {'key': 'scoring', 'label': '评分指标', 'type': 'select', 'default': 'auto',
             'options': ['auto', 'accuracy', 'f1', 'roc_auc', 'r2', 'neg_mean_squared_error',
                         'neg_mean_absolute_error', 'silhouette']},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'halving_grid_search': {
        'name': '减半网格搜索 (Halving Grid)',
        'category': '朴素搜索',
        'desc': '逐步淘汰差的参数组合，效率高于普通网格搜索',
        'params': [
            {'key': 'cv', 'label': '交叉验证折数', 'type': 'int', 'default': 5, 'range': [2, 10]},
            {'key': 'factor', 'label': '淘汰因子', 'type': 'int', 'default': 3, 'range': [2, 10]},
            {'key': 'n_jobs', 'label': '并行进程数', 'type': 'int', 'default': -1, 'range': [-1, 16]},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'bayesian_search': {
        'name': '贝叶斯搜索 (Bayesian Optimization)',
        'category': '高阶搜索',
        'desc': '基于历史评估结果，智能选择下一个参数组合，高效利用评估资源',
        'params': [
            {'key': 'n_iter', 'label': '搜索总轮数', 'type': 'int', 'default': 30, 'range': [5, 200]},
            {'key': 'init_points', 'label': '初始随机探索点', 'type': 'int', 'default': 5, 'range': [3, 20]},
            {'key': 'acq', 'label': '采集函数', 'type': 'select', 'default': 'ucb',
             'options': ['ucb', 'ei', 'poi']},
            {'key': 'kappa', 'label': 'UCB探索因子κ', 'type': 'float', 'default': 2.576, 'range': [0.1, 10.0]},
            {'key': 'xi', 'label': 'EI/POI改进量ξ', 'type': 'float', 'default': 0.01, 'range': [0.0, 1.0]},
            {'key': 'cv', 'label': '交叉验证折数', 'type': 'int', 'default': 3, 'range': [2, 10]},
            {'key': 'scoring', 'label': '评分指标', 'type': 'select', 'default': 'auto',
             'options': ['auto', 'accuracy', 'f1', 'roc_auc', 'r2', 'neg_mean_squared_error']},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
    'successive_halving': {
        'name': '逐步淘汰搜索 (Successive Halving)',
        'category': '高阶搜索',
        'desc': '逐轮淘汰表现差的候选，将资源集中到最优参数组合上',
        'params': [
            {'key': 'n_candidates', 'label': '初始候选数', 'type': 'int', 'default': 30, 'range': [10, 200]},
            {'key': 'factor', 'label': '淘汰因子', 'type': 'int', 'default': 3, 'range': [2, 5]},
            {'key': 'cv', 'label': '交叉验证折数', 'type': 'int', 'default': 3, 'range': [2, 10]},
            {'key': 'random_state', 'label': '随机种子', 'type': 'int', 'default': 42, 'range': [0, 9999]},
        ]
    },
}

@search_bp.route('/registry', methods=['GET'])
def get_registry():
    result = [{'key': k, **v} for k, v in SEARCH_REGISTRY.items()]
    return jsonify({'code': 0, 'data': result})

@search_bp.route('/list', methods=['GET'])
def list_configs():
    return jsonify({'code': 0, 'data': list_items('search_configs')})

@search_bp.route('/<sid>', methods=['GET'])
def get_config(sid):
    item = get_item('search_configs', sid)
    if not item:
        return jsonify({'code': 1, 'msg': '搜索配置不存在'})
    return jsonify({'code': 0, 'data': item})

@search_bp.route('/save', methods=['POST'])
def save_config():
    data = request.json
    name = data.get('name')
    search_key = data.get('search_key')
    if not name:
        return jsonify({'code': 1, 'msg': '请输入配置名称'})
    if search_key not in SEARCH_REGISTRY:
        return jsonify({'code': 1, 'msg': f'搜索方法 {search_key} 不存在'})
    item = {
        'id': data.get('id', new_id()),
        'name': name,
        'desc': data.get('desc', ''),
        'search_key': search_key,
        'search_name': SEARCH_REGISTRY[search_key]['name'],
        'category': SEARCH_REGISTRY[search_key]['category'],
        'param_values': data.get('param_values', {}),
    }
    saved = save_item('search_configs', item)
    return jsonify({'code': 0, 'data': saved, 'msg': '搜索配置保存成功'})

@search_bp.route('/<sid>', methods=['DELETE'])
def delete_config(sid):
    delete_item('search_configs', sid)
    return jsonify({'code': 0, 'msg': '删除成功'})
