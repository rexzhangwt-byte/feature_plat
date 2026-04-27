"""
Python特征挖掘平台 - 主服务入口
"""
import os
import sys
from flask import Flask, send_from_directory
from flask_cors import CORS
from flask_socketio import SocketIO

# 注册所有API蓝图
from api.dataset_api import dataset_bp
from api.feature_api import feature_bp
from api.label_api import label_bp
from api.feature_select_api import feature_select_bp
from api.visualization_api import visualization_bp
from api.model_api import model_bp
from api.search_api import search_bp
from api.pipeline_api import pipeline_bp
from api.result_api import result_bp

app = Flask(__name__, static_folder='../frontend/dist', static_url_path='')
app.config['SECRET_KEY'] = 'feature-mining-platform-secret'
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
app.config['RESULT_FOLDER'] = os.path.join(os.path.dirname(__file__), 'results')
app.config['CONFIG_FOLDER'] = os.path.join(os.path.dirname(__file__), 'configs')
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB

CORS(app, resources={r"/api/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# 注册蓝图
app.register_blueprint(dataset_bp, url_prefix='/api/dataset')
app.register_blueprint(feature_bp, url_prefix='/api/feature')
app.register_blueprint(label_bp, url_prefix='/api/label')
app.register_blueprint(feature_select_bp, url_prefix='/api/feature-select')
app.register_blueprint(visualization_bp, url_prefix='/api/visualization')
app.register_blueprint(model_bp, url_prefix='/api/model')
app.register_blueprint(search_bp, url_prefix='/api/search')
app.register_blueprint(pipeline_bp, url_prefix='/api/pipeline')
app.register_blueprint(result_bp, url_prefix='/api/result')

# 将socketio实例注入pipeline模块
from api import pipeline_api
pipeline_api.socketio = socketio

@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve(path):
    if path and os.path.exists(os.path.join(app.static_folder, path)):
        return send_from_directory(app.static_folder, path)
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/health')
def health():
    return {'status': 'ok', 'message': '特征挖掘平台运行中'}

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)
    os.makedirs(app.config['CONFIG_FOLDER'], exist_ok=True)
    print("🚀 特征挖掘平台启动中...")
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
