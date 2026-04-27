"""
持久化存储核心 - JSON文件存储配置和元数据
"""
import json
import os
import uuid
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(BASE_DIR, 'configs')

def _get_store_path(category: str) -> str:
    path = os.path.join(CONFIG_DIR, f'{category}.json')
    return path

def _load(category: str) -> dict:
    path = _get_store_path(category)
    if not os.path.exists(path):
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def _save(category: str, data: dict):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    path = _get_store_path(category)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)

def new_id() -> str:
    return str(uuid.uuid4())[:8]

def now_str() -> str:
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

# ---- 通用 CRUD ----
def list_items(category: str) -> list:
    store = _load(category)
    return list(store.values())

def get_item(category: str, item_id: str) -> dict:
    store = _load(category)
    return store.get(item_id)

def save_item(category: str, item: dict) -> dict:
    store = _load(category)
    if 'id' not in item:
        item['id'] = new_id()
    item['updated_at'] = now_str()
    if 'created_at' not in item:
        item['created_at'] = now_str()
    store[item['id']] = item
    _save(category, store)
    return item

def delete_item(category: str, item_id: str) -> bool:
    store = _load(category)
    if item_id in store:
        del store[item_id]
        _save(category, store)
        return True
    return False

def update_item(category: str, item_id: str, updates: dict) -> dict:
    store = _load(category)
    if item_id not in store:
        return None
    store[item_id].update(updates)
    store[item_id]['updated_at'] = now_str()
    _save(category, store)
    return store[item_id]
