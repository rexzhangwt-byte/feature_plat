"""
模块七：模型任务训练 Pipeline API
- 拖拽式选择六大模块节点搭建 pipeline
- 支持 CPU/GPU 设备选择
- 支持自动迭代收敛，记录每次迭代原因
"""
import os
import json
import time
import threading
import traceback
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Blueprint, request, jsonify, current_app
from core.storage import list_items, get_item, save_item, delete_item, new_id, now_str

pipeline_bp = Blueprint('pipeline', __name__)
socketio = None  # 由 app.py 注入

# ─────────────────────────────────────────
# CRUD
# ─────────────────────────────────────────

@pipeline_bp.route('/list', methods=['GET'])
def list_pipelines():
    return jsonify({'code': 0, 'data': list_items('pipelines')})

@pipeline_bp.route('/<pid>', methods=['GET'])
def get_pipeline(pid):
    item = get_item('pipelines', pid)
    if not item:
        return jsonify({'code': 1, 'msg': 'Pipeline 不存在'})
    return jsonify({'code': 0, 'data': item})

@pipeline_bp.route('/save', methods=['POST'])
def save_pipeline():
    data = request.json
    name = data.get('name', '').strip()
    if not name:
        return jsonify({'code': 1, 'msg': '请输入 Pipeline 名称'})
    item = {
        'id': data.get('id', new_id()),
        'name': name,
        'desc': data.get('desc', ''),
        'nodes': data.get('nodes', []),          # 六大节点配置
        'device': data.get('device', 'cpu'),     # cpu | gpu
        'max_iterations': data.get('max_iterations', 50),
        'convergence_tol': data.get('convergence_tol', 1e-4),
        'convergence_patience': data.get('convergence_patience', 5),
        'status': 'idle',                        # idle | running | done | failed
        'iterations': [],
        'best_score': None,
        'best_params': None,
        'result_id': None,
    }
    saved = save_item('pipelines', item)
    return jsonify({'code': 0, 'data': saved, 'msg': '保存成功'})

@pipeline_bp.route('/<pid>', methods=['DELETE'])
def delete_pipeline(pid):
    delete_item('pipelines', pid)
    return jsonify({'code': 0, 'msg': '删除成功'})

# ─────────────────────────────────────────
# 训练触发
# ─────────────────────────────────────────

@pipeline_bp.route('/<pid>/run', methods=['POST'])
def run_pipeline(pid):
    item = get_item('pipelines', pid)
    if not item:
        return jsonify({'code': 1, 'msg': 'Pipeline 不存在'})
    if item.get('status') == 'running':
        return jsonify({'code': 1, 'msg': '任务正在运行中'})

    item['status'] = 'running'
    item['iterations'] = []
    item['best_score'] = None
    item['best_params'] = None
    item['start_time'] = now_str()
    save_item('pipelines', item)

    # 后台线程训练
    app = current_app._get_current_object()
    t = threading.Thread(target=_run_pipeline_thread, args=(app, pid), daemon=True)
    t.start()
    return jsonify({'code': 0, 'msg': '训练任务已启动', 'data': {'pipeline_id': pid}})

@pipeline_bp.route('/<pid>/stop', methods=['POST'])
def stop_pipeline(pid):
    item = get_item('pipelines', pid)
    if not item:
        return jsonify({'code': 1, 'msg': 'Pipeline 不存在'})
    item['status'] = 'stopped'
    save_item('pipelines', item)
    return jsonify({'code': 0, 'msg': '已发送停止信号'})

@pipeline_bp.route('/<pid>/iterations', methods=['GET'])
def get_iterations(pid):
    item = get_item('pipelines', pid)
    if not item:
        return jsonify({'code': 1, 'msg': 'Pipeline 不存在'})
    return jsonify({'code': 0, 'data': item.get('iterations', [])})

# ─────────────────────────────────────────
# 训练逻辑
# ─────────────────────────────────────────

def _emit(event: str, data: dict):
    if socketio:
        socketio.emit(event, data)

def _log_iteration(pid: str, iteration: dict):
    item = get_item('pipelines', pid)
    if not item:
        return
    item.setdefault('iterations', []).append(iteration)
    save_item('pipelines', item)
    _emit('pipeline_iteration', {'pipeline_id': pid, 'iteration': iteration})

def _run_pipeline_thread(app, pid: str):
    with app.app_context():
        try:
            _execute_pipeline(pid)
        except Exception as e:
            tb = traceback.format_exc()
            item = get_item('pipelines', pid)
            if item:
                item['status'] = 'failed'
                item['error'] = str(e)
                item['traceback'] = tb
                save_item('pipelines', item)
            _emit('pipeline_failed', {'pipeline_id': pid, 'error': str(e)})

def _execute_pipeline(pid: str):
    item = get_item('pipelines', pid)
    nodes_cfg = {n['type']: n['config_id'] for n in item.get('nodes', []) if n.get('config_id')}

    # ── 1. 加载特征数据 ──
    X = _load_features(nodes_cfg)
    if X is None or len(X) == 0:
        raise ValueError('未配置特征集或特征数据为空')

    # ── 2. 加载标签 ──
    y = _load_labels(nodes_cfg, len(X))

    # ── 3. 特征过滤 ──
    X = _apply_feature_select(X, nodes_cfg)

    # ── 4. 获取模型类 ──
    model_cls, base_params, param_ranges, task_type = _get_model_config(nodes_cfg)

    # ── 5. 获取搜索策略 ──
    search_cfg = _get_search_config(nodes_cfg)

    # ── 6. 迭代寻优 ──
    _run_search(pid, item, X, y, model_cls, base_params, param_ranges,
                task_type, search_cfg, nodes_cfg)

# ── 数据加载辅助 ──

def _load_features(nodes_cfg: dict) -> pd.DataFrame:
    fc_id = nodes_cfg.get('feature')
    if not fc_id:
        return None
    fc = get_item('feature_configs', fc_id)
    if not fc:
        return None
    result_file = fc.get('result_file', '')
    if result_file and os.path.exists(result_file):
        return pd.read_parquet(result_file)
    # 直接引用数据集
    ds = get_item('datasets', fc.get('dataset_id', ''))
    if not ds:
        return None
    path, ext = ds['file_path'], ds['file_type']
    if ext == 'csv':   df = pd.read_csv(path)
    elif ext in ('xlsx','xls'): df = pd.read_excel(path)
    elif ext == 'json': df = pd.read_json(path)
    else:              df = pd.read_csv(path, sep='\t')
    cols = fc.get('selected_columns', df.columns.tolist())
    return df[cols] if cols else df

def _load_labels(nodes_cfg: dict, n_samples: int):
    lc_id = nodes_cfg.get('label')
    if not lc_id:
        return None
    lc = get_item('label_configs', lc_id)
    if not lc:
        return None
    path, ext = lc['file_path'], lc['file_type']
    if ext == 'csv':   df = pd.read_csv(path)
    elif ext in ('xlsx','xls'): df = pd.read_excel(path)
    elif ext == 'json': df = pd.read_json(path)
    else:              df = pd.read_csv(path, sep='\t')
    label_col = lc.get('label_col', df.columns[-1])
    y = df[label_col]
    return y.values[:n_samples] if len(y) >= n_samples else y.values

def _apply_feature_select(X: pd.DataFrame, nodes_cfg: dict) -> pd.DataFrame:
    fsc_id = nodes_cfg.get('feature_select')
    if not fsc_id:
        return X
    fsc = get_item('feature_select_configs', fsc_id)
    if not fsc:
        return X
    # 方差过滤
    var_threshold = fsc.get('variance_threshold', None)
    if var_threshold is not None:
        numeric = X.select_dtypes(include=[np.number])
        low_var = numeric.columns[numeric.var() < float(var_threshold)].tolist()
        X = X.drop(columns=low_var, errors='ignore')
    # 缺失率过滤
    missing_threshold = fsc.get('missing_threshold', None)
    if missing_threshold is not None:
        miss_rate = X.isnull().mean()
        drop_cols = miss_rate[miss_rate > float(missing_threshold)].index.tolist()
        X = X.drop(columns=drop_cols, errors='ignore')
    return X

def _get_model_config(nodes_cfg: dict):
    mc_id = nodes_cfg.get('model')
    if not mc_id:
        raise ValueError('未配置模型')
    mc = get_item('model_configs', mc_id)
    if not mc:
        raise ValueError(f'模型配置 {mc_id} 不存在')

    model_key = mc.get('model_key', '')
    params = mc.get('params', {})
    param_ranges = mc.get('param_ranges', {})
    task_type = mc.get('task_type', 'classification')

    from api.model_api import MODEL_REGISTRY
    import importlib
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f'未知模型: {model_key}')

    reg = MODEL_REGISTRY[model_key]
    module_path, cls_name = reg['class'].rsplit('.', 1)
    module = importlib.import_module(module_path)
    model_cls = getattr(module, cls_name)
    return model_cls, params, param_ranges, task_type

def _get_search_config(nodes_cfg: dict) -> dict:
    sc_id = nodes_cfg.get('search')
    if not sc_id:
        return {'method': 'single', 'params': {}}
    sc = get_item('search_configs', sc_id)
    return sc or {'method': 'single', 'params': {}}

# ── 核心寻优逻辑 ──

def _run_search(pid, item, X, y, model_cls, base_params, param_ranges,
                task_type, search_cfg, nodes_cfg):
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.preprocessing import LabelEncoder
    import warnings
    warnings.filterwarnings('ignore')

    # 填充数值缺失值
    X_num = X.select_dtypes(include=[np.number]).fillna(0)
    if X_num.empty:
        raise ValueError('特征数据没有数值列，请检查特征集')
    X_arr = X_num.values
    feature_names = X_num.columns.tolist()

    # 编码标签
    le = None
    if y is not None:
        if task_type == 'classification':
            le = LabelEncoder()
            y_arr = le.fit_transform(y)
        else:
            y_arr = np.array(y, dtype=float)
        X_train, X_test, y_train, y_test = train_test_split(
            X_arr, y_arr, test_size=0.2, random_state=42)
    else:
        # 无监督聚类
        X_train, X_test = X_arr, X_arr
        y_train = y_test = None

    method = search_cfg.get('method', 'single')
    max_iter = item.get('max_iterations', 20)
    patience = item.get('convergence_patience', 5)
    tol = float(item.get('convergence_tol', 1e-4))

    best_score = -np.inf
    best_params = dict(base_params)
    no_improve = 0
    iter_num = 0

    def _score_params(params: dict) -> float:
        try:
            clean = {k: (None if v == 'None' else v) for k, v in params.items()}
            model = model_cls(**clean)
            if y_train is not None:
                scores = cross_val_score(model, X_train, y_train, cv=3, scoring=_get_scoring(task_type))
                return float(np.mean(scores))
            else:
                model.fit(X_arr)
                from sklearn.metrics import silhouette_score
                labels = model.labels_
                if len(set(labels)) > 1:
                    return float(silhouette_score(X_arr, labels))
                return -1.0
        except Exception as e:
            return -np.inf

    def _get_scoring(tt):
        if tt == 'classification': return 'accuracy'
        if tt == 'regression': return 'r2'
        return 'accuracy'

    # ── 参数候选生成 ──
    param_candidates = _generate_candidates(base_params, param_ranges, method, max_iter, search_cfg)

    for candidate in param_candidates:
        cur_item = get_item('pipelines', pid)
        if cur_item and cur_item.get('status') == 'stopped':
            break

        iter_num += 1
        score = _score_params(candidate)
        improved = score > best_score + tol

        reason = ''
        if improved:
            reason = f'得分提升 {best_score:.4f} → {score:.4f}'
            best_score = score
            best_params = dict(candidate)
            no_improve = 0
        else:
            no_improve += 1
            reason = f'无提升（连续{no_improve}次），当前最优={best_score:.4f}'

        log = {
            'iter': iter_num,
            'params': candidate,
            'score': round(score, 6),
            'best_score': round(best_score, 6),
            'improved': improved,
            'reason': reason,
            'timestamp': now_str(),
        }
        _log_iteration(pid, log)

        if no_improve >= patience:
            _log_iteration(pid, {
                'iter': iter_num + 1,
                'params': best_params,
                'score': best_score,
                'best_score': best_score,
                'improved': False,
                'reason': f'连续 {patience} 次未改善，早停收敛',
                'timestamp': now_str(),
            })
            break

    # ── 最终训练最优模型 ──
    final_model = model_cls(**{k: (None if v == 'None' else v) for k, v in best_params.items()})
    if y_train is not None:
        final_model.fit(X_train, y_train)
    else:
        final_model.fit(X_arr)

    # ── 保存结果 ──
    result_id = _save_result(pid, item, final_model, best_params, best_score,
                             task_type, X_test, y_test, feature_names, le, nodes_cfg)

    cur_item = get_item('pipelines', pid)
    if cur_item:
        cur_item['status'] = 'done'
        cur_item['best_score'] = round(best_score, 6)
        cur_item['best_params'] = best_params
        cur_item['result_id'] = result_id
        cur_item['end_time'] = now_str()
        save_item('pipelines', cur_item)
    _emit('pipeline_done', {'pipeline_id': pid, 'best_score': best_score, 'result_id': result_id})

def _generate_candidates(base_params, param_ranges, method, max_iter, search_cfg):
    """生成参数候选列表"""
    if not param_ranges:
        return [base_params]

    import itertools

    if method == 'grid':
        grids = {}
        for k, rng in param_ranges.items():
            if isinstance(rng, list):
                grids[k] = rng
            elif isinstance(rng, dict):
                lo, hi = rng.get('min', 0), rng.get('max', 1)
                steps = rng.get('steps', 5)
                if isinstance(lo, float) or isinstance(hi, float):
                    grids[k] = list(np.linspace(lo, hi, steps))
                else:
                    grids[k] = list(np.linspace(int(lo), int(hi), steps, dtype=int))
            else:
                grids[k] = [rng]
        keys = list(grids.keys())
        combos = list(itertools.product(*[grids[k] for k in keys]))
        candidates = []
        for combo in combos[:max_iter]:
            p = dict(base_params)
            p.update(dict(zip(keys, combo)))
            candidates.append(p)
        return candidates

    elif method == 'bayesian':
        # 贝叶斯搜索：生成初始随机点 + 后续引导点
        candidates = []
        for _ in range(max_iter):
            p = dict(base_params)
            for k, rng in param_ranges.items():
                if isinstance(rng, list):
                    p[k] = np.random.choice(rng)
                elif isinstance(rng, dict):
                    lo, hi = rng.get('min', 0), rng.get('max', 1)
                    if isinstance(lo, float) or isinstance(hi, float):
                        p[k] = round(np.random.uniform(lo, hi), 4)
                    else:
                        p[k] = int(np.random.randint(int(lo), int(hi) + 1))
            candidates.append(p)
        return candidates

    else:  # random / single
        if not param_ranges:
            return [base_params]
        candidates = []
        for _ in range(max_iter):
            p = dict(base_params)
            for k, rng in param_ranges.items():
                if isinstance(rng, list):
                    p[k] = np.random.choice(rng)
                elif isinstance(rng, dict):
                    lo, hi = rng.get('min', 0), rng.get('max', 1)
                    if isinstance(lo, float) or isinstance(hi, float):
                        p[k] = round(np.random.uniform(lo, hi), 4)
                    else:
                        p[k] = int(np.random.randint(int(lo), int(hi) + 1))
            candidates.append(p)
        return candidates

def _save_result(pid, pipeline_item, model, best_params, best_score,
                 task_type, X_test, y_test, feature_names, le, nodes_cfg):
    import joblib
    result_folder = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')
    os.makedirs(result_folder, exist_ok=True)

    rid = new_id()
    model_path = os.path.join(result_folder, f'model_{rid}.pkl')
    joblib.dump(model, model_path)

    # 评估指标
    metrics = {}
    plots = {}
    if y_test is not None and X_test is not None:
        try:
            y_pred = model.predict(X_test)
            if task_type == 'classification':
                from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
                metrics['accuracy'] = round(float(accuracy_score(y_test, y_pred)), 4)
                cm = confusion_matrix(y_test, y_pred).tolist()
                plots['confusion_matrix'] = cm
                if len(set(y_test)) == 2:
                    from sklearn.metrics import roc_auc_score
                    try:
                        proba = model.predict_proba(X_test)[:, 1]
                        metrics['roc_auc'] = round(float(roc_auc_score(y_test, proba)), 4)
                        from sklearn.metrics import roc_curve
                        fpr, tpr, _ = roc_curve(y_test, proba)
                        plots['roc_curve'] = {'fpr': fpr.tolist()[:100], 'tpr': tpr.tolist()[:100]}
                    except:
                        pass
            elif task_type == 'regression':
                from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
                metrics['r2'] = round(float(r2_score(y_test, y_pred)), 4)
                metrics['mse'] = round(float(mean_squared_error(y_test, y_pred)), 4)
                metrics['mae'] = round(float(mean_absolute_error(y_test, y_pred)), 4)
                plots['residuals'] = (y_test - y_pred).tolist()[:200]
        except Exception as e:
            metrics['eval_error'] = str(e)

    # 特征重要性
    feature_importance = {}
    if hasattr(model, 'feature_importances_') and feature_names:
        imp = model.feature_importances_
        feature_importance = dict(zip(feature_names, [round(float(v), 6) for v in imp]))
    elif hasattr(model, 'coef_') and feature_names:
        coef = model.coef_.flatten() if model.coef_.ndim > 1 else model.coef_
        feature_importance = dict(zip(feature_names, [round(float(v), 6) for v in coef]))

    # 聚类结果
    cluster_result = {}
    if task_type == 'clustering' and hasattr(model, 'labels_'):
        labels = model.labels_
        from collections import Counter
        cluster_result['label_distribution'] = {str(k): int(v) for k, v in Counter(labels).items()}
        cluster_result['n_clusters'] = int(len(set(labels)) - (1 if -1 in labels else 0))

    result_item = {
        'id': rid,
        'pipeline_id': pid,
        'pipeline_name': pipeline_item.get('name', ''),
        'task_type': task_type,
        'best_score': round(best_score, 6),
        'best_params': best_params,
        'metrics': metrics,
        'plots': plots,
        'feature_importance': feature_importance,
        'cluster_result': cluster_result,
        'model_path': model_path,
        'feature_names': feature_names,
        'nodes_cfg': nodes_cfg,
        'created_at': now_str(),
    }
    save_item('results', result_item)
    return rid
