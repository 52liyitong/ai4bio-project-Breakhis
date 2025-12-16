"""
模型定义模块
"""
from .simple_cnn import SimpleCNN
from .ctranspath import CTransPath, get_ctranspath_model

# 尝试导入TransPath原始实现
try:
    from .ctranspath_legacy import get_ctranspath_legacy
    LEGACY_AVAILABLE = True
except:
    LEGACY_AVAILABLE = False
    get_ctranspath_legacy = None

# 导入DAF-MMD Net
try:
    from .daf_mmd_net import DAF_MMD_Net
    DAF_MMD_AVAILABLE = True
except Exception as e:
    print(f"Warning: Could not import DAF_MMD_Net: {e}")
    DAF_MMD_AVAILABLE = False
    DAF_MMD_Net = None

__all__ = [
    'SimpleCNN', 
    'CTransPath', 
    'get_ctranspath_model', 
    'get_ctranspath_legacy', 
    'LEGACY_AVAILABLE',
    'DAF_MMD_Net',
    'DAF_MMD_AVAILABLE'
]

