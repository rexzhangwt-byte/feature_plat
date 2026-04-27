"""
模块四：特征选择配置模块 API
- 低质量特征过滤策略
- 特征重要性配置
- 特征权重策略
"""
import os
import json
import pandas as pd
import numpy as np
from flask import Blueprint, request, jsonify
from core.storage import list_items, get_item, save_item, delete_item, new_id, now_str

feature_select_bp = Blueprint('feature_select', __name__)

# ========== 配置 CRUD ==========

@feature_select_bp.route('/list', methods=['GET'])
def list_configs():
    return jsonify({'code': 0, 'data': list_items('feature_select_configs')})

@feature_select_bp.route('/<sid>', methods=['GET'])
def get_config(sid):
    item = get_item('feature_select_configs', sid)
    if not item:
        return jsonify({'code': 1, 'msg': '配置不存在'})
    return jsonify({'code': 0, 'data': item})

@feature_select_bp.route('/save', methods=['POST'])
def save_config():
    data = request.json
    name = data.get('name')
    if not name:
        return jsonify({'code': 1, 'msg': '请输入配置名称'})
    item = {
        'id': data.get('id', new_id()),
        'name': name,
        'desc': data.get('desc', ''),
        # 过滤策略
        'filter_rules': data.get('filter_rules', []),
        # 特征重要性配置
        'importance_config': data.get('importance_config', {}),
        # 权重配置
        'weight_config': data.get('weight_config', {}),
    }
    saved = save_item('feature_select_configs', item)
    return jsonify({'code': 0, 'data': saved, 'msg': '保存成功'})

@feature_select_bp.route('/<sid>', methods=['DELETE'])
def delete_config(sid):
    delete_item('feature_select_configs', sid)
    return jsonify({'code': 0, 'msg': '删除成功'})

# ========== 过滤规则模板 ==========

@feature_select_bp.route('/filter-templates', methods=['GET'])
def filter_templates():
    templates = [
        {
            'key': 'missing_rate',
            'label': '缺失率过滤',
            'desc': '过滤缺失值比例超过阈值的特征',
            'params': [{'name': 'threshold', 'label': '最大缺失率(%)', 'type': 'float', 'default': 30}]
        },
        {
            'key': 'variance',
            'label': '方差过滤',
            'desc': '过滤方差低于阈值的特征（低方差特征信息量少）',
            'params': [{'name': 'threshold', 'label': '最小方差', 'type': 'float', 'default': 0.01}]
        },
        {
            'key': 'unique_ratio',
            'label': '唯一值比率过滤',
            'desc': '过滤唯一值比例过高（接近ID列）或过低（接近常量列）的特征',
            'params': [
                {'name': 'min_ratio', 'label': '最小唯一值比例(%)', 'type': 'float', 'default': 1},
                {'name': 'max_ratio', 'label': '最大唯一值比例(%)', 'type': 'float', 'default': 95},
            ]
        },
        {
            'key': 'constant',
            'label': '常量特征过滤',
            'desc': '过滤值完全相同的特征',
            'params': []
        },
        {
            'key': 'value_range',
            'label': '值范围过滤',
            'desc': '只保留特定列值在指定范围内的样本行',
            'params': [
                {'name': 'column', 'label': '目标列', 'type': 'string', 'default': ''},
                {'name': 'min_val', 'label': '最小值', 'type': 'float', 'default': None},
                {'name': 'max_val', 'label': '最大值', 'type': 'float', 'default': None},
            ]
        },
        {
            'key': 'correlation',
            'label': '高相关性过滤',
            'desc': '过滤彼此高度相关的特征（保留其中一个）',
            'params': [{'name': 'threshold', 'label': '相关系数阈值', 'type': 'float', 'default': 0.95}]
        },
        {
            'key': 'top_k',
            'label': 'Top-K特征保留',
            'desc': '按重要性保留前K个特征',
            'params': [{'name': 'k', 'label': 'K值', 'type': 'int', 'default': 20}]
        },
    ]
    return jsonify({'code': 0, 'data': templates})

# ========== 执行过滤 ==========

def _load_feature_df(feature_id: str) -> pd.DataFrame:
    from api.feature_api import load_feature_df
    return load_feature_df(feature_id)

@feature_select_bp.route('/apply', methods=['POST'])
def apply_filter():
    """对特征集应用过滤规则，返回过滤后的特征列表"""
    data = request.json
    feature_id = data.get('feature_id')
    rules = data.get('filter_rules', [])

    try:
        fc = get_item('feature_configs', feature_id)
        if not fc:
            return jsonify({'code': 1, 'msg': '特征集不存在'})
        result_file = fc.get('result_file', '')
        if result_file and os.path.exists(result_file):
            df = pd.read_parquet(result_file)
        else:
            from api.feature_api import load_dataset_df
            df = load_dataset_df(fc['dataset_id'])
            cols = fc.get('selected_columns', df.columns.tolist())
            df = df[cols] if cols else df
    except Exception as e:
        return jsonify({'code': 1, 'msg': f'加载特征集失败: {e}'})

    original_cols = df.columns.tolist()
    removed = []
    kept = original_cols.copy()
    report = []

    for rule in rules:
        rtype = rule.get('type')
        params = rule.get('params', {})

        if rtype == 'missing_rate':
            threshold = float(params.get('threshold', 30)) / 100
            missing = df[kept].isnull().mean()
            bad = missing[missing > threshold].index.tolist()
            for c in bad:
                if c in kept:
                    kept.remove(c)
                    removed.append(c)
            report.append({'rule': '缺失率过滤', 'removed': bad, 'threshold': f'>{threshold*100}%'})

        elif rtype == 'variance':
            threshold = float(params.get('threshold', 0.01))
            num_cols = df[kept].select_dtypes(include=[np.number]).columns.tolist()
            var = df[num_cols].var()
            bad = var[var < threshold].index.tolist()
            for c in bad:
                if c in kept:
                    kept.remove(c)
                    removed.append(c)
            report.append({'rule': '方差过滤', 'removed': bad, 'threshold': f'<{threshold}'})

        elif rtype == 'constant':
            bad = [c for c in kept if df[c].nunique() <= 1]
            for c in bad:
                kept.remove(c)
                removed.append(c)
            report.append({'rule': '常量特征过滤', 'removed': bad})

        elif rtype == 'unique_ratio':
            min_r = float(params.get('min_ratio', 1)) / 100
            max_r = float(params.get('max_ratio', 95)) / 100
            total = len(df)
            bad = []
            for c in kept:
                ratio = df[c].nunique() / total
                if ratio < min_r or ratio > max_r:
                    bad.append(c)
            for c in bad:
                kept.remove(c)
                removed.append(c)
            report.append({'rule': '唯一值比率过滤', 'removed': bad})

        elif rtype == 'correlation':
            threshold = float(params.get('threshold', 0.95))
            num_cols = [c for c in kept if c in df.select_dtypes(include=[np.number]).columns]
            if len(num_cols) > 1:
                corr = df[num_cols].corr().abs()
                upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
                bad = [c for c in upper.columns if any(upper[c] > threshold)]
                for c in bad:
                    if c in kept:
                        kept.remove(c)
                        removed.append(c)
                report.append({'rule': '高相关性过滤', 'removed': bad, 'threshold': f'>{threshold}'})

        elif rtype == 'top_k':
            k = int(params.get('k', 20))
            if len(kept) > k:
                bad = kept[k:]
                kept = kept[:k]
                removed.extend(bad)
                report.append({'rule': f'Top-{k}保留', 'removed': bad})

    return jsonify({'code': 0, 'data': {
        'original_count': len(original_cols),
        'kept_count': len(kept),
        'removed_count': len(removed),
        'kept_columns': kept,
        'removed_columns': removed,
        'report': report,
    }})

# ========== 特征重要性分析 ==========

@feature_select_bp.route('/importance', methods=['POST'])
def calc_importance():
    data = request.json
    feature_id = data.get('feature_id')
    label_id = data.get('label_id')
    method = data.get('method', 'mutual_info')  # mutual_info | random_forest | chi2 | correlation

    try:
        # 加载特征
        fc = get_item('feature_configs', feature_id)
        result_file = fc.get('result_file', '')
        if result_file and os.path.exists(result_file):
            X_df = pd.read_parquet(result_file)
        else:
            from api.feature_api import load_dataset_df
            X_df = load_dataset_df(fc['dataset_id'])
            cols = fc.get('selected_columns', X_df.columns.tolist())
            X_df = X_df[cols] if cols else X_df

        # 加载标签
        lc = get_item('label_configs', label_id)
        ext = lc['file_type']
        if ext == 'csv': y_df = pd.read_csv(lc['file_path'])
        elif ext in ('xlsx','xls'): y_df = pd.read_excel(lc['file_path'])
        elif ext == 'json': y_df = pd.read_json(lc['file_path'])
        else: y_df = pd.read_csv(lc['file_path'], sep='\t')
        y = y_df[lc['label_col']]

        # 对齐长度
        min_len = min(len(X_df), len(y))
        X_df = X_df.iloc[:min_len].copy()
        y = y.iloc[:min_len].copy()

        # 只用数值列
        num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
        X = X_df[num_cols].fillna(0)

        importances = {}
        if method == 'mutual_info':
            from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
            task = lc.get('task_type', 'classification')
            if task == 'regression':
                scores = mutual_info_regression(X, y)
            else:
                scores = mutual_info_classif(X, y.astype(str))
            importances = dict(zip(num_cols, scores.tolist()))

        elif method == 'random_forest':
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            task = lc.get('task_type', 'classification')
            if task == 'regression':
                model = RandomForestRegressor(n_estimators=50, random_state=42)
            else:
                model = RandomForestClassifier(n_estimators=50, random_state=42)
            model.fit(X, y)
            importances = dict(zip(num_cols, model.feature_importances_.tolist()))

        elif method == 'correlation':
            corr = X.apply(lambda col: abs(col.corr(pd.to_numeric(y, errors='coerce'))))
            importances = {k: float(v) for k, v in corr.items()}

        # 排序
        sorted_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)
        result = [{'feature': k, 'importance': round(float(v), 6)} for k, v in sorted_imp]
        return jsonify({'code': 0, 'data': result})

    except Exception as e:
        return jsonify({'code': 1, 'msg': f'重要性计算失败: {str(e)}'})
