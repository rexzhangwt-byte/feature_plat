"""
模块一：数据集配置模块 API
- 支持本地数据集上传
- 支持SSH远端数据集接入
- 支持数据集结构可视化
"""
import os
import json
import pandas as pd
import numpy as np
from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from core.storage import list_items, get_item, save_item, delete_item, new_id, now_str

dataset_bp = Blueprint('dataset', __name__)

ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls', 'json', 'parquet', 'txt'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_dataframe(file_path: str, file_type: str = None) -> pd.DataFrame:
    if file_type is None:
        file_type = file_path.rsplit('.', 1)[-1].lower()
    if file_type == 'csv':
        return pd.read_csv(file_path)
    elif file_type in ('xlsx', 'xls'):
        return pd.read_excel(file_path)
    elif file_type == 'json':
        return pd.read_json(file_path)
    elif file_type == 'parquet':
        return pd.read_parquet(file_path)
    elif file_type == 'txt':
        return pd.read_csv(file_path, sep='\t')
    raise ValueError(f"Unsupported file type: {file_type}")

def get_df_schema(df: pd.DataFrame) -> dict:
    schema = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        null_count = int(df[col].isnull().sum())
        unique_count = int(df[col].nunique())
        sample = df[col].dropna().head(5).tolist()
        # 转换为可JSON序列化格式
        sample = [float(v) if isinstance(v, (np.floating, np.integer)) else str(v) for v in sample]
        col_info = {
            'name': col,
            'dtype': dtype,
            'null_count': null_count,
            'null_rate': round(null_count / len(df) * 100, 2),
            'unique_count': unique_count,
            'sample': sample,
        }
        if dtype in ('int64', 'float64', 'int32', 'float32'):
            col_info['min'] = float(df[col].min()) if not df[col].isnull().all() else None
            col_info['max'] = float(df[col].max()) if not df[col].isnull().all() else None
            col_info['mean'] = float(df[col].mean()) if not df[col].isnull().all() else None
        schema.append(col_info)
    return schema

# ========== 列表 & 上传 ==========

@dataset_bp.route('/list', methods=['GET'])
def list_datasets():
    datasets = list_items('datasets')
    return jsonify({'code': 0, 'data': datasets})

@dataset_bp.route('/upload', methods=['POST'])
def upload_dataset():
    if 'file' not in request.files:
        return jsonify({'code': 1, 'msg': '未选择文件'})
    file = request.files['file']
    name = request.form.get('name', file.filename)
    desc = request.form.get('desc', '')
    if file.filename == '':
        return jsonify({'code': 1, 'msg': '文件名为空'})
    if not allowed_file(file.filename):
        return jsonify({'code': 1, 'msg': f'不支持的文件格式，支持：{ALLOWED_EXTENSIONS}'})
    
    upload_folder = current_app.config['UPLOAD_FOLDER']
    os.makedirs(upload_folder, exist_ok=True)
    
    filename = secure_filename(file.filename)
    file_id = new_id()
    saved_name = f"{file_id}_{filename}"
    file_path = os.path.join(upload_folder, saved_name)
    file.save(file_path)
    
    file_type = filename.rsplit('.', 1)[-1].lower()
    try:
        df = load_dataframe(file_path, file_type)
        schema = get_df_schema(df)
        item = {
            'id': file_id,
            'name': name,
            'desc': desc,
            'type': 'local',
            'file_path': file_path,
            'file_type': file_type,
            'filename': filename,
            'rows': len(df),
            'cols': len(df.columns),
            'columns': df.columns.tolist(),
            'schema': schema,
            'created_at': now_str(),
        }
        save_item('datasets', item)
        return jsonify({'code': 0, 'data': item, 'msg': '上传成功'})
    except Exception as e:
        os.remove(file_path)
        return jsonify({'code': 1, 'msg': f'解析文件失败: {str(e)}'})

# ========== SSH 远端接入 ==========

@dataset_bp.route('/ssh/connect', methods=['POST'])
def ssh_connect():
    data = request.json
    host = data.get('host')
    port = int(data.get('port', 22))
    username = data.get('username')
    password = data.get('password', '')
    key_path = data.get('key_path', '')
    remote_path = data.get('remote_path')
    name = data.get('name', f'SSH-{host}')
    desc = data.get('desc', '')
    
    if not all([host, username, remote_path]):
        return jsonify({'code': 1, 'msg': '请填写host、username、remote_path'})
    try:
        import paramiko
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        if key_path and os.path.exists(key_path):
            ssh.connect(host, port=port, username=username, key_filename=key_path, timeout=15)
        else:
            ssh.connect(host, port=port, username=username, password=password, timeout=15)
        
        sftp = ssh.open_sftp()
        upload_folder = current_app.config['UPLOAD_FOLDER']
        os.makedirs(upload_folder, exist_ok=True)
        
        file_id = new_id()
        filename = os.path.basename(remote_path)
        local_path = os.path.join(upload_folder, f"{file_id}_{filename}")
        sftp.get(remote_path, local_path)
        sftp.close()
        ssh.close()
        
        file_type = filename.rsplit('.', 1)[-1].lower()
        df = load_dataframe(local_path, file_type)
        schema = get_df_schema(df)
        item = {
            'id': file_id,
            'name': name,
            'desc': desc,
            'type': 'ssh',
            'ssh_host': host,
            'ssh_port': port,
            'ssh_user': username,
            'remote_path': remote_path,
            'file_path': local_path,
            'file_type': file_type,
            'filename': filename,
            'rows': len(df),
            'cols': len(df.columns),
            'columns': df.columns.tolist(),
            'schema': schema,
            'created_at': now_str(),
        }
        save_item('datasets', item)
        return jsonify({'code': 0, 'data': item, 'msg': 'SSH接入成功'})
    except Exception as e:
        return jsonify({'code': 1, 'msg': f'SSH连接失败: {str(e)}'})

# ========== 数据集详情 & 预览 ==========

@dataset_bp.route('/<dataset_id>', methods=['GET'])
def get_dataset(dataset_id):
    item = get_item('datasets', dataset_id)
    if not item:
        return jsonify({'code': 1, 'msg': '数据集不存在'})
    return jsonify({'code': 0, 'data': item})

@dataset_bp.route('/<dataset_id>/preview', methods=['GET'])
def preview_dataset(dataset_id):
    item = get_item('datasets', dataset_id)
    if not item:
        return jsonify({'code': 1, 'msg': '数据集不存在'})
    page = int(request.args.get('page', 1))
    page_size = int(request.args.get('page_size', 20))
    try:
        df = load_dataframe(item['file_path'], item['file_type'])
        total = len(df)
        start = (page - 1) * page_size
        end = start + page_size
        page_df = df.iloc[start:end]
        # 转换 NaN 为 None
        records = page_df.where(pd.notna(page_df), None).to_dict(orient='records')
        # 转换numpy类型
        def convert(v):
            if isinstance(v, (np.integer,)): return int(v)
            if isinstance(v, (np.floating,)): return None if np.isnan(v) else float(v)
            return v
        records = [{k: convert(v) for k, v in row.items()} for row in records]
        return jsonify({'code': 0, 'data': {
            'records': records,
            'total': total,
            'page': page,
            'page_size': page_size,
            'columns': df.columns.tolist(),
        }})
    except Exception as e:
        return jsonify({'code': 1, 'msg': str(e)})

@dataset_bp.route('/<dataset_id>/schema', methods=['GET'])
def dataset_schema(dataset_id):
    item = get_item('datasets', dataset_id)
    if not item:
        return jsonify({'code': 1, 'msg': '数据集不存在'})
    return jsonify({'code': 0, 'data': {'schema': item.get('schema', []), 'rows': item.get('rows', 0), 'cols': item.get('cols', 0)}})

@dataset_bp.route('/<dataset_id>', methods=['DELETE'])
def delete_dataset(dataset_id):
    item = get_item('datasets', dataset_id)
    if not item:
        return jsonify({'code': 1, 'msg': '数据集不存在'})
    file_path = item.get('file_path')
    if file_path and os.path.exists(file_path):
        os.remove(file_path)
    from core.storage import delete_item
    delete_item('datasets', dataset_id)
    return jsonify({'code': 0, 'msg': '删除成功'})
