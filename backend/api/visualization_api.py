"""
模块五：特征分布可视化模块 API
- 单列变化曲线
- 全量分布分析
- 多特征对比
"""
import os
import json
import pandas as pd
import numpy as np
from flask import Blueprint, request, jsonify
from core.storage import get_item

visualization_bp = Blueprint('visualization', __name__)


def _load_feature_df(feature_id: str) -> pd.DataFrame:
    fc = get_item('feature_configs', feature_id)
    if not fc:
        raise ValueError(f'特征集 {feature_id} 不存在')
    result_file = fc.get('result_file', '')
    if result_file and os.path.exists(result_file):
        return pd.read_parquet(result_file)
    from api.feature_api import load_dataset_df
    df = load_dataset_df(fc['dataset_id'])
    cols = fc.get('selected_columns', df.columns.tolist())
    return df[cols] if cols else df


def _convert_to_json_safe(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


@visualization_bp.route('/distribution', methods=['POST'])
def distribution():
    """单列分布分析"""
    data = request.json
    feature_id = data.get('feature_id')
    column = data.get('column')
    bins = int(data.get('bins', 30))

    try:
        df = _load_feature_df(feature_id)
        if column not in df.columns:
            return jsonify({'code': 1, 'msg': f'列 {column} 不存在'})
        s = df[column].dropna()
        result = {'column': column, 'total': len(df), 'null_count': int(df[column].isnull().sum())}

        if pd.api.types.is_numeric_dtype(s):
            hist, bin_edges = np.histogram(s, bins=bins)
            desc = s.describe()
            result.update({
                'type': 'numeric',
                'histogram': {'counts': hist.tolist(), 'bins': [round(b, 4) for b in bin_edges.tolist()]},
                'stats': {
                    'min': float(desc['min']),
                    'max': float(desc['max']),
                    'mean': float(desc['mean']),
                    'std': float(desc['std']),
                    'median': float(s.median()),
                    'q25': float(s.quantile(0.25)),
                    'q75': float(s.quantile(0.75)),
                    'skew': float(s.skew()),
                    'kurtosis': float(s.kurtosis()),
                },
                'box': {
                    'min': float(s.min()),
                    'q1': float(s.quantile(0.25)),
                    'median': float(s.median()),
                    'q3': float(s.quantile(0.75)),
                    'max': float(s.max()),
                    'outliers': s[(s < s.quantile(0.05)) | (s > s.quantile(0.95))].sample(min(50, len(s))).tolist()
                }
            })
        else:
            vc = s.value_counts().head(30)
            result.update({
                'type': 'categorical',
                'unique_count': int(s.nunique()),
                'top_values': [{'label': str(k), 'count': int(v)} for k, v in vc.items()],
            })
        return jsonify({'code': 0, 'data': result})
    except Exception as e:
        return jsonify({'code': 1, 'msg': str(e)})


@visualization_bp.route('/timeseries', methods=['POST'])
def timeseries():
    """单列时序曲线（按索引）"""
    data = request.json
    feature_id = data.get('feature_id')
    column = data.get('column')
    sample_n = int(data.get('sample_n', 200))

    try:
        df = _load_feature_df(feature_id)
        if column not in df.columns:
            return jsonify({'code': 1, 'msg': f'列 {column} 不存在'})
        s = df[column]
        if len(s) > sample_n:
            idx = np.linspace(0, len(s)-1, sample_n, dtype=int)
            s = s.iloc[idx]
            indices = idx.tolist()
        else:
            indices = list(range(len(s)))
        
        values = [None if pd.isna(v) else (float(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else str(v)) for v in s.tolist()]
        return jsonify({'code': 0, 'data': {
            'column': column,
            'indices': indices,
            'values': values,
        }})
    except Exception as e:
        return jsonify({'code': 1, 'msg': str(e)})


@visualization_bp.route('/correlation', methods=['POST'])
def correlation():
    """特征相关性矩阵"""
    data = request.json
    feature_id = data.get('feature_id')
    columns = data.get('columns', [])
    max_cols = int(data.get('max_cols', 20))

    try:
        df = _load_feature_df(feature_id)
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if columns:
            num_cols = [c for c in columns if c in num_cols]
        num_cols = num_cols[:max_cols]
        corr = df[num_cols].corr().fillna(0)
        return jsonify({'code': 0, 'data': {
            'columns': num_cols,
            'matrix': corr.values.tolist(),
        }})
    except Exception as e:
        return jsonify({'code': 1, 'msg': str(e)})


@visualization_bp.route('/scatter', methods=['POST'])
def scatter():
    """两列散点图"""
    data = request.json
    feature_id = data.get('feature_id')
    x_col = data.get('x_col')
    y_col = data.get('y_col')
    color_col = data.get('color_col', '')
    sample_n = int(data.get('sample_n', 500))

    try:
        df = _load_feature_df(feature_id)
        sub = df[[c for c in [x_col, y_col, color_col] if c and c in df.columns]].dropna()
        if len(sub) > sample_n:
            sub = sub.sample(sample_n, random_state=42)
        result = {
            'x': sub[x_col].tolist() if x_col in sub else [],
            'y': sub[y_col].tolist() if y_col in sub else [],
            'x_col': x_col,
            'y_col': y_col,
        }
        if color_col and color_col in sub:
            result['color'] = sub[color_col].astype(str).tolist()
            result['color_col'] = color_col
        return jsonify({'code': 0, 'data': result})
    except Exception as e:
        return jsonify({'code': 1, 'msg': str(e)})


@visualization_bp.route('/multi-compare', methods=['POST'])
def multi_compare():
    """多列统计对比"""
    data = request.json
    feature_id = data.get('feature_id')
    columns = data.get('columns', [])

    try:
        df = _load_feature_df(feature_id)
        num_cols = [c for c in columns if c in df.select_dtypes(include=[np.number]).columns]
        if not num_cols:
            num_cols = df.select_dtypes(include=[np.number]).columns[:10].tolist()
        stats = []
        for col in num_cols:
            s = df[col].dropna()
            if len(s) == 0:
                continue
            stats.append({
                'column': col,
                'mean': float(s.mean()),
                'std': float(s.std()),
                'min': float(s.min()),
                'q25': float(s.quantile(0.25)),
                'median': float(s.median()),
                'q75': float(s.quantile(0.75)),
                'max': float(s.max()),
                'missing_rate': round(df[col].isnull().mean() * 100, 2),
            })
        return jsonify({'code': 0, 'data': stats})
    except Exception as e:
        return jsonify({'code': 1, 'msg': str(e)})
