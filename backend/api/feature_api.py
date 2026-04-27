"""
模块二：特征计算配置模块 API
- 支持直接使用数据集作为特征
- 支持拖拽式特征计算画布
- 支持多种数学计算方式
- 支持生成新特征集归档及下载
"""
import os
import json
import pandas as pd
import numpy as np
from flask import Blueprint, request, jsonify, send_file, current_app
from core.storage import list_items, get_item, save_item, delete_item, new_id, now_str

feature_bp = Blueprint('feature', __name__)

# ========== 特征集列表 ==========

@feature_bp.route('/list', methods=['GET'])
def list_features():
    items = list_items('feature_configs')
    return jsonify({'code': 0, 'data': items})

@feature_bp.route('/<fid>', methods=['GET'])
def get_feature(fid):
    item = get_item('feature_configs', fid)
    if not item:
        return jsonify({'code': 1, 'msg': '特征配置不存在'})
    return jsonify({'code': 0, 'data': item})

@feature_bp.route('/save', methods=['POST'])
def save_feature_config():
    data = request.json
    name = data.get('name')
    if not name:
        return jsonify({'code': 1, 'msg': '请输入配置名称'})
    item = {
        'id': data.get('id', new_id()),
        'name': name,
        'desc': data.get('desc', ''),
        'source_type': data.get('source_type', 'direct'),  # direct | computed
        'dataset_id': data.get('dataset_id', ''),
        'selected_columns': data.get('selected_columns', []),
        'canvas_nodes': data.get('canvas_nodes', []),
        'canvas_edges': data.get('canvas_edges', []),
        'result_columns': data.get('result_columns', []),
        'result_file': data.get('result_file', ''),
    }
    saved = save_item('feature_configs', item)
    return jsonify({'code': 0, 'data': saved, 'msg': '保存成功'})

@feature_bp.route('/<fid>', methods=['DELETE'])
def delete_feature(fid):
    delete_item('feature_configs', fid)
    return jsonify({'code': 0, 'msg': '删除成功'})

# ========== 计算执行 ==========

MATH_OPS = {
    'add': lambda cols, df: df[cols].sum(axis=1),
    'subtract': lambda cols, df: df[cols[0]] - df[cols[1]] if len(cols) == 2 else df[cols].diff(axis=1).iloc[:, -1],
    'multiply': lambda cols, df: df[cols].prod(axis=1),
    'divide': lambda cols, df: df[cols[0]] / df[cols[1]].replace(0, np.nan) if len(cols) == 2 else None,
    'mean': lambda cols, df: df[cols].mean(axis=1),
    'median': lambda cols, df: df[cols].median(axis=1),
    'std': lambda cols, df: df[cols].std(axis=1),
    'max': lambda cols, df: df[cols].max(axis=1),
    'min': lambda cols, df: df[cols].min(axis=1),
    'sum': lambda cols, df: df[cols].sum(axis=1),
    'abs': lambda cols, df: df[cols[0]].abs(),
    'log': lambda cols, df: np.log1p(df[cols[0]].clip(lower=0)),
    'sqrt': lambda cols, df: np.sqrt(df[cols[0]].clip(lower=0)),
    'square': lambda cols, df: df[cols[0]] ** 2,
    'normalize': lambda cols, df: (df[cols[0]] - df[cols[0]].min()) / (df[cols[0]].max() - df[cols[0]].min() + 1e-9),
    'zscore': lambda cols, df: (df[cols[0]] - df[cols[0]].mean()) / (df[cols[0]].std() + 1e-9),
    'rank': lambda cols, df: df[cols[0]].rank(pct=True),
    'lag': lambda cols, df: df[cols[0]].shift(1),
    'diff': lambda cols, df: df[cols[0]].diff(1),
    'rolling_mean': lambda cols, df: df[cols[0]].rolling(3, min_periods=1).mean(),
    'rolling_std': lambda cols, df: df[cols[0]].rolling(3, min_periods=1).std(),
    'cumsum': lambda cols, df: df[cols[0]].cumsum(),
}

def load_dataset_df(dataset_id: str) -> pd.DataFrame:
    from core.storage import get_item as _get
    ds = _get('datasets', dataset_id)
    if not ds:
        raise ValueError(f'数据集 {dataset_id} 不存在')
    ext = ds['file_type']
    path = ds['file_path']
    if ext == 'csv': return pd.read_csv(path)
    elif ext in ('xlsx','xls'): return pd.read_excel(path)
    elif ext == 'json': return pd.read_json(path)
    elif ext == 'parquet': return pd.read_parquet(path)
    else: return pd.read_csv(path, sep='\t')

def load_feature_df(feature_id: str) -> pd.DataFrame:
    fc = get_item('feature_configs', feature_id)
    if not fc:
        raise ValueError(f'特征集 {feature_id} 不存在')
    result_file = fc.get('result_file', '')
    if result_file and os.path.exists(result_file):
        return pd.read_parquet(result_file)
    # 直接引用数据集
    return load_dataset_df(fc['dataset_id'])[fc.get('selected_columns', [])]

@feature_bp.route('/compute', methods=['POST'])
def compute_features():
    """执行画布定义的特征计算流"""
    data = request.json
    feature_config_id = data.get('feature_config_id')
    nodes = data.get('nodes', [])
    edges = data.get('edges', [])
    output_name = data.get('output_name', f'feature_{new_id()}')

    # 构建节点映射
    node_map = {n['id']: n for n in nodes}
    # 拓扑排序 - 简化版
    result_cols = {}  # node_id -> Series or DataFrame

    # 先处理数据源节点
    source_dfs = {}
    for node in nodes:
        if node['type'] == 'dataset':
            try:
                source_dfs[node['id']] = load_dataset_df(node['data']['dataset_id'])
            except Exception as e:
                return jsonify({'code': 1, 'msg': f'加载数据集失败: {e}'})
        elif node['type'] == 'feature_set':
            try:
                source_dfs[node['id']] = load_feature_df(node['data']['feature_id'])
            except Exception as e:
                return jsonify({'code': 1, 'msg': f'加载特征集失败: {e}'})

    if not source_dfs:
        return jsonify({'code': 1, 'msg': '没有数据源节点'})

    # 以第一个数据源为基础
    base_df = list(source_dfs.values())[0].copy()
    result_df = base_df.copy()

    # 处理计算节点
    computed = {}
    for node in nodes:
        if node['type'] != 'operation':
            continue
        op = node['data'].get('op')
        col_inputs = node['data'].get('columns', [])
        out_name = node['data'].get('output_name', f'{op}_{node["id"]}')

        # 找输入列（可能来自原始数据或之前的计算）
        available_cols = list(result_df.columns) + list(computed.keys())
        cols_to_use = [c for c in col_inputs if c in available_cols]

        if not cols_to_use:
            continue

        try:
            # 临时把computed列加入df
            temp_df = result_df.copy()
            for k, v in computed.items():
                temp_df[k] = v

            if op in MATH_OPS:
                series = MATH_OPS[op](cols_to_use, temp_df)
                if series is not None:
                    computed[out_name] = series
        except Exception as e:
            return jsonify({'code': 1, 'msg': f'计算节点 {node["id"]} ({op}) 失败: {e}'})

    # 合并计算结果
    for k, v in computed.items():
        result_df[k] = v

    # 保存结果
    result_folder = current_app.config['RESULT_FOLDER']
    os.makedirs(result_folder, exist_ok=True)
    fid = new_id()
    result_file = os.path.join(result_folder, f'feature_{fid}.parquet')
    result_df.to_parquet(result_file, index=False)

    # 归档配置
    feature_item = {
        'id': fid,
        'name': output_name,
        'desc': data.get('desc', ''),
        'source_type': 'computed',
        'dataset_id': '',
        'canvas_nodes': nodes,
        'canvas_edges': edges,
        'result_columns': result_df.columns.tolist(),
        'result_file': result_file,
        'rows': len(result_df),
        'cols': len(result_df.columns),
    }
    save_item('feature_configs', feature_item)

    return jsonify({'code': 0, 'data': {
        'feature_id': fid,
        'name': output_name,
        'columns': result_df.columns.tolist(),
        'rows': len(result_df),
        'preview': result_df.head(5).where(pd.notna(result_df.head(5)), None).to_dict(orient='records'),
    }, 'msg': '特征计算完成'})

@feature_bp.route('/<fid>/download', methods=['GET'])
def download_feature(fid):
    item = get_item('feature_configs', fid)
    if not item:
        return jsonify({'code': 1, 'msg': '特征集不存在'})
    result_file = item.get('result_file', '')
    fmt = request.args.get('fmt', 'csv')
    if not result_file or not os.path.exists(result_file):
        # 直接引用数据集
        try:
            df = load_dataset_df(item['dataset_id'])
            cols = item.get('selected_columns', df.columns.tolist())
            df = df[cols]
        except:
            return jsonify({'code': 1, 'msg': '无法加载特征数据'})
    else:
        df = pd.read_parquet(result_file)

    result_folder = current_app.config['RESULT_FOLDER']
    if fmt == 'csv':
        out_path = os.path.join(result_folder, f'feature_{fid}.csv')
        df.to_csv(out_path, index=False)
        return send_file(out_path, as_attachment=True, download_name=f'{item["name"]}.csv')
    else:
        return send_file(result_file, as_attachment=True, download_name=f'{item["name"]}.parquet')

@feature_bp.route('/ops', methods=['GET'])
def list_ops():
    ops = [
        {'key': 'add', 'label': '求和 (Add)', 'category': '基础运算', 'multi_col': True},
        {'key': 'subtract', 'label': '相减 (Subtract)', 'category': '基础运算', 'multi_col': True},
        {'key': 'multiply', 'label': '相乘 (Multiply)', 'category': '基础运算', 'multi_col': True},
        {'key': 'divide', 'label': '相除 (Divide)', 'category': '基础运算', 'multi_col': True},
        {'key': 'mean', 'label': '平均值 (Mean)', 'category': '统计汇聚', 'multi_col': True},
        {'key': 'median', 'label': '中位数 (Median)', 'category': '统计汇聚', 'multi_col': True},
        {'key': 'std', 'label': '标准差 (Std)', 'category': '统计汇聚', 'multi_col': True},
        {'key': 'max', 'label': '最大值 (Max)', 'category': '统计汇聚', 'multi_col': True},
        {'key': 'min', 'label': '最小值 (Min)', 'category': '统计汇聚', 'multi_col': True},
        {'key': 'sum', 'label': '累加 (Sum)', 'category': '统计汇聚', 'multi_col': True},
        {'key': 'abs', 'label': '绝对值 (Abs)', 'category': '数学变换', 'multi_col': False},
        {'key': 'log', 'label': '对数 (Log1p)', 'category': '数学变换', 'multi_col': False},
        {'key': 'sqrt', 'label': '平方根 (Sqrt)', 'category': '数学变换', 'multi_col': False},
        {'key': 'square', 'label': '平方 (Square)', 'category': '数学变换', 'multi_col': False},
        {'key': 'normalize', 'label': '归一化 (MinMax)', 'category': '归一化', 'multi_col': False},
        {'key': 'zscore', 'label': 'Z标准化 (ZScore)', 'category': '归一化', 'multi_col': False},
        {'key': 'rank', 'label': '分位排名 (Rank)', 'category': '排名', 'multi_col': False},
        {'key': 'lag', 'label': '滞后1期 (Lag)', 'category': '时序', 'multi_col': False},
        {'key': 'diff', 'label': '差分 (Diff)', 'category': '时序', 'multi_col': False},
        {'key': 'rolling_mean', 'label': '滚动均值3期', 'category': '时序', 'multi_col': False},
        {'key': 'rolling_std', 'label': '滚动标准差3期', 'category': '时序', 'multi_col': False},
        {'key': 'cumsum', 'label': '累计求和 (CumSum)', 'category': '时序', 'multi_col': False},
    ]
    return jsonify({'code': 0, 'data': ops})

@feature_bp.route('/<fid>/preview', methods=['GET'])
def preview_feature(fid):
    item = get_item('feature_configs', fid)
    if not item:
        return jsonify({'code': 1, 'msg': '特征集不存在'})
    try:
        result_file = item.get('result_file', '')
        if result_file and os.path.exists(result_file):
            df = pd.read_parquet(result_file)
        else:
            df = load_dataset_df(item['dataset_id'])
            cols = item.get('selected_columns', df.columns.tolist())
            df = df[cols] if cols else df
        page = int(request.args.get('page', 1))
        page_size = int(request.args.get('page_size', 20))
        total = len(df)
        start = (page - 1) * page_size
        records = df.iloc[start:start+page_size].where(pd.notna(df.iloc[start:start+page_size]), None).to_dict(orient='records')
        def conv(v):
            if isinstance(v, (np.integer,)): return int(v)
            if isinstance(v, (np.floating,)): return None if np.isnan(v) else float(v)
            return v
        records = [{k: conv(v) for k,v in r.items()} for r in records]
        return jsonify({'code': 0, 'data': {'records': records, 'total': total, 'columns': df.columns.tolist()}})
    except Exception as e:
        return jsonify({'code': 1, 'msg': str(e)})
