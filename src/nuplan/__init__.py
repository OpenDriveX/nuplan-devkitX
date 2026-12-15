"""nuPlan devkitX package entry point."""

import os

if os.environ.get("NUPLAN_FAST", "1").strip().lower() not in ("0", "false", "no", "off"):
    try:
        from nuplan._fast.yaml_loader import enable_fast_yaml_loader

        enable_fast_yaml_loader()
    except Exception:
        pass
