import logging

import uvicorn

from .api.app import create_app
from .config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
s = get_settings()
uvicorn.run(
    create_app(s), host=s.host, port=s.port, log_level="info", access_log=False,
    ssl_certfile=s.tls_cert or None, ssl_keyfile=s.tls_key or None,
    ws_max_size=5_000_000, ws_ping_interval=20, ws_ping_timeout=30,
)
