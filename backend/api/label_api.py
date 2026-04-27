"""
模块三：标签集导入配置模块 API
- 支持导入标签集
- 显示标签分布
- 支持标签集配置命名
"""
import os
import json
import pandas as pd
import numpy as np
from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from core.storage import list_items, get_item, save_item, delete_item, new_id, now_str

label_bp = Blueprint('label', __name__)

ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls', 'json', 'txt'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@label_bp.route('/list', methods=['GET'])
def list_labels():
    items = list_items('label_configs')
    return jsonify({'code': 0, 'data': items})

@label_bp.route('/<lid>', methods=['GET'])
def get_label(lid):
    item = get_item('label_configs', lid)
    if not item:
        return jsonify({'code': 1, 'msg': '标签集不存在'})
    return jsonify({'code': 0, 'data': item})

@label_bp.route('/upload', methods=['POST'])
def upload_label():
    if 'file' not in request.files:
        return jsonify({'code': 1, 'msg': '未选择文件'})
    file = request.files['file']
    name = request.form.get('name', file.filename)
    desc = request.form.get('desc', '')
    label_col = request.form.get('label_col', '')
    id_col = request.form.get('id_col', '')
    task_type = request.form.get('task_type', 'classification')  # classification | regression | clustering

    if not allowed_file(file.filename):
        return jsonify({'code': 1, 'msg': f'不支持的文件格式'})

    upload_folder = current_app.config['UPLOAD_FOLDER']
    os.makedirs(upload_folder, exist_ok=True)
    filename = secure_filename(file.filename)
    fid = new_id()
    saved_name = f"label_{fid}_{filename}"
    file_path = os.path.join(upload_folder, saved_name)
    file.save(file_path)

    try:
        ext = filename.rsplit('.', 1)[-1].lower()
        if ext == 'csv': df = pd.read_csv(file_path)
        elif ext in ('xlsx','xls'): df = pd.read_excel(file_path)
        elif ext == 'json': df = pd.read_json(file_path)
        else: df = pd.read_csv(file_path, sep='\t')

        columns = df.columns.tolist()
        # 自动推断标签列
        if not label_col:
            label_col = columns[-1]
        if label_col not in columns:
            return jsonify({'code': 1, 'msg': f'标签列 {label_col} 不存在于文件中'})

        label_series = df[label_col]
        distribution = _calc_distribution(label_series, task_type)

        item = {
            'id': fid,
            'name': name,
            'desc': desc,
            'file_path': file_path,
            'file_type': ext,
            'filename': filename,
            'columns': columns,
            'label_col': label_col,
            'id_col': id_col,
            'task_type': task_type,
            'rows': len(df),
            'distribution': distribution,
        }
        save_item('label_configs', item)
        return jsonify({'code': 0, 'data': item, 'msg': '标签集导入成功'})
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        return jsonify({'code': 1, 'msg': f'解析失败: {str(e)}'})

def _calc_distribution(series: pd.Series, task_type: str) -> dict:
    if task_type == 'classification':
        vc = series.value_counts()
        total = len(series)
        classes = []
        for label, count in vc.items():
            classes.append({
                'label': str(label),
                'count': int(count),
                'ratio': round(float(count) / total * 100, 2),
            })
        return {
            'type': 'classification',
            'num_classes': int(series.nunique()),
            'total': total,
            'null_count': int(series.isnull().sum()),
            'classes': classes,
        }
    elif task_type == 'regression':
        desc = series.describe()
        hist, bin_edges = np.histogram(series.dropna(), bins=20)
        return {
            'type': 'regression',
            'total': len(series),
            'null_count': int(series.isnull().sum()),
            'min': float(desc['min']),
            'max': float(desc['max']),
            'mean': float(desc['mean']),
            'std': float(desc['std']),
            'median': float(series.median()),
            'histogram': {
                'counts': hist.tolist(),
                'bins': bin_edges.tolist(),
            }
        }
    else:
        return {
            'type': 'other',
            'total': len(series),
            'unique': int(series.nunique()),
        }

@label_bp.route('/save', methods=['POST'])
def save_label_config():
    """直接保存标签配置（不上传文件，用于编辑已有配置）"""
    data = request.json
    lid = data.get('id', new_id())
    item = get_item('label_configs', lid)
    if not item:
        return jsonify({'code': 1, 'msg': '标签集不存在'})
    item.update({
        'name': data.get('name', item['name']),
        'desc': data.get('desc', item.get('desc', '')),
        'label_col': data.get('label_col', item['label_col']),
        'id_col': data.get('id_col', item.get('id_col', '')),
        'task_type': data.get('task_type', item['task_type']),
    })
    # 重新计算分布
    try:
        ext = item['file_type']
        path = item['file_path']
        if ext == 'csv': df = pd.read_csv(path)
        elif ext in ('xlsx','xls'): df = pd.read_excel(path)
        elif ext == 'json': df = pd.read_json(path)
        else: df = pd.read_csv(path, sep='\t')
        item['distribution'] = _calc_distribution(df[item['label_col']], item['task_type'])
    except:
        pass
    save_item('label_configs', item)
    return jsonify({'code': 0, 'data': item, 'msg': '更新成功'})

@label_bp.route('/<lid>', methods=['DELETE'])
def delete_label(lid):
    item = get_item('label_configs', lid)
    if item:
        fp = item.get('file_path', '')
        if fp and os.path.exists(fp):
            os.remove(fp)
    delete_item('label_configs', lid)
    return jsonify({'code': 0, 'msg': '删除成功'})

@label_bp.route('/<lid>/distribution', methods=['GET'])
def get_distribution(lid):
    item = get_item('label_configs', lid)
    if not item:
        return jsonify({'code': 1, 'msg': '标签集不存在'})
    return jsonify({'code': 0, 'data': item.get('distribution', {})})
