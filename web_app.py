#!/usr/bin/env python3
"""启动网页版 AI 摄影 Coach。"""
from __future__ import annotations

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "web.server:app",
        host="0.0.0.0",
        port=7860,
        reload=False,
    )
