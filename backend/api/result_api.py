"""
模块八：模型结果归档及评估 API
- 支持模型结果归档和评估可视化
- 聚类结果归档及可视化
- 权重类模型归档权重
- 记录最优模型参数配置、特征配置
"""
import os
import json
import numpy as np
import pandas as pd
from flask import Blueprint, request, jsonify, send_file, current_app
from core.storage import list_items, get_item, save_item, delete_item, new_id, now_str

result_bp = Blueprint('result', __name__)


@result_bp.route('/list', methods=['GET'])
def list_results():
    pipeline_id = request.args.get('pipeline_id')
    items = list_items('results')
    if pipeline_id:
        items = [i for i in items if i.get('pipeline_id') == pipeline_id]
    # 不返回大字段
    slim = []
    for it in items:
        slim.append({k: v for k, v in it.items() if k not in ('plots',)})
    return jsonify({'code': 0, 'data': slim})


@result_bp.route('/<rid>', methods=['GET'])
def get_result(rid):
    item = get_item('results', rid)
    if not item:
        return jsonify({'code': 1, 'msg': '结果不存在'})
    return jsonify({'code': 0, 'data': item})


@result_bp.route('/<rid>', methods=['DELETE'])
def delete_result(rid):
    item = get_item('results', rid)
    if item:
        model_path = item.get('model_path', '')
        if model_path and os.path.exists(model_path):
            os.remove(model_path)
    delete_item('results', rid)
    return jsonify({'code': 0, 'msg': '删除成功'})


@result_bp.route('/<rid>/download_model', methods=['GET'])
def download_model(rid):
    item = get_item('results', rid)
    if not item:
        return jsonify({'code': 1, 'msg': '结果不存在'})
    model_path = item.get('model_path', '')
    if not model_path or not os.path.exists(model_path):
        return jsonify({'code': 1, 'msg': '模型文件不存在'})
    name = item.get('pipeline_name', 'model')
    return send_file(model_path, as_attachment=True,
                     download_name=f'{name}_best_model.pkl')


@result_bp.route('/<rid>/feature_importance', methods=['GET'])
def feature_importance(rid):
    item = get_item('results', rid)
    if not item:
        return jsonify({'code': 1, 'msg': '结果不存在'})
    fi = item.get('feature_importance', {})
    # 排序
    sorted_fi = sorted(fi.items(), key=lambda x: abs(x[1]), reverse=True)
    return jsonify({'code': 0, 'data': [{'feature': k, 'importance': v} for k, v in sorted_fi]})


@result_bp.route('/<rid>/plots', methods=['GET'])
def get_plots(rid):
    item = get_item('results', rid)
    if not item:
        return jsonify({'code': 1, 'msg': '结果不存在'})
    return jsonify({'code': 0, 'data': item.get('plots', {})})


@result_bp.route('/<rid>/cluster_viz', methods=['GET'])
def cluster_viz(rid):
    """聚类结果 PCA 2D 可视化数据"""
    item = get_item('results', rid)
    if not item:
        return jsonify({'code': 1, 'msg': '结果不存在'})
    if item.get('task_type') != 'clustering':
        return jsonify({'code': 1, 'msg': '非聚类任务'})

    try:
        import joblib
        from sklearn.decomposition import PCA

        model_path = item.get('model_path', '')
        if not model_path or not os.path.exists(model_path):
            return jsonify({'code': 1, 'msg': '模型文件不存在'})
        model = joblib.load(model_path)

        # 重新加载特征数据
        nodes_cfg = item.get('nodes_cfg', {})
        fc_id = nodes_cfg.get('feature')
        if not fc_id:
            return jsonify({'code': 1, 'msg': '无特征配置'})
        fc = get_item('feature_configs', fc_id)
        if not fc:
            return jsonify({'code': 1, 'msg': '特征集不存在'})

        result_file = fc.get('result_file', '')
        if result_file and os.path.exists(result_file):
            df = pd.read_parquet(result_file)
        else:
            ds = get_item('datasets', fc.get('dataset_id', ''))
            if not ds:
                return jsonify({'code': 1, 'msg': '数据集不存在'})
            path, ext = ds['file_path'], ds['file_type']
            if ext == 'csv':   df = pd.read_csv(path)
            elif ext in ('xlsx','xls'): df = pd.read_excel(path)
            else:              df = pd.read_csv(path)
            cols = fc.get('selected_columns', df.columns.tolist())
            df = df[cols] if cols else df

        X = df.select_dtypes(include=[np.number]).fillna(0).values
        labels = model.labels_ if hasattr(model, 'labels_') else model.predict(X)

        # PCA 降维到 2D
        n_components = min(2, X.shape[1])
        pca = PCA(n_components=n_components)
        X2d = pca.fit_transform(X)

        points = []
        for i in range(min(2000, len(X2d))):
            points.append({
                'x': round(float(X2d[i, 0]), 4),
                'y': round(float(X2d[i, 1]), 4) if n_components > 1 else 0.0,
                'cluster': int(labels[i]),
            })

        return jsonify({'code': 0, 'data': {
            'points': points,
            'n_clusters': item.get('cluster_result', {}).get('n_clusters', 0),
            'explained_variance': [round(float(v), 4) for v in pca.explained_variance_ratio_],
        }})
    except Exception as e:
        return jsonify({'code': 1, 'msg': str(e)})


@result_bp.route('/<rid>/summary', methods=['GET'])
def get_summary(rid):
    """返回完整归档摘要：参数 + 特征 + 指标"""
    item = get_item('results', rid)
    if not item:
        return jsonify({'code': 1, 'msg': '结果不存在'})

    # 丰富特征信息
    nodes_cfg = item.get('nodes_cfg', {})
    feature_info = {}
    fc_id = nodes_cfg.get('feature')
    if fc_id:
        fc = get_item('feature_configs', fc_id)
        if fc:
            feature_info = {
                'id': fc['id'],
                'name': fc.get('name', ''),
                'columns': fc.get('result_columns', fc.get('selected_columns', [])),
                'rows': fc.get('rows', 0),
            }

    model_info = {}
    mc_id = nodes_cfg.get('model')
    if mc_id:
        mc = get_item('model_configs', mc_id)
        if mc:
            model_info = {
                'id': mc['id'],
                'name': mc.get('name', ''),
                'model_key': mc.get('model_key', ''),
            }

    summary = {
        'result_id': rid,
        'pipeline_id': item.get('pipeline_id'),
        'pipeline_name': item.get('pipeline_name'),
        'task_type': item.get('task_type'),
        'best_score': item.get('best_score'),
        'best_params': item.get('best_params'),
        'metrics': item.get('metrics'),
        'feature_info': feature_info,
        'model_info': model_info,
        'feature_importance_top10': sorted(
            item.get('feature_importance', {}).items(),
            key=lambda x: abs(x[1]), reverse=True
        )[:10],
        'cluster_result': item.get('cluster_result'),
        'created_at': item.get('created_at'),
    }
    return jsonify({'code': 0, 'data': summary})
