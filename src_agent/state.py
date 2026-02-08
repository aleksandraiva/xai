# src/state.py

# This variable holds the ModelWrapper instance
_CURRENT_WRAPPER = None

def set_active_wrapper(wrapper):
    """Sets the global model wrapper."""
    global _CURRENT_WRAPPER
    _CURRENT_WRAPPER = wrapper

def get_active_wrapper():
    """Retrieves the global model wrapper."""
    return _CURRENT_WRAPPER