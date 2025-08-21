import logging
from functools import wraps

def get_logger(name="tiktok"):
    return logging.getLogger(name)

def log_time(section):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_logger()
            import time
            start = time.time()
            logger.info(f"[{section}] started")
            result = func(*args, **kwargs)
            elapsed = time.time() - start
            logger.info(f"[{section}] finished, elapsed: {elapsed:.2f} seconds")
            return result
        return wrapper
    return decorator 