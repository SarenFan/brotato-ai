"""Install the BrotatoAI UDP state bridge via Godot 3.x override.cfg + user:// script.

Zero modifications to Brotato.pck and zero dependency on Steam Workshop.
To uninstall, simply delete Brotato/override.cfg.
"""
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
MOD_SCRIPT = ROOT / "mod" / "BrotatoAI-StateBridge" / "mod_main.gd"
APPDATA_BROTATO = Path(os.environ["APPDATA"]) / "Brotato"
USER_SCRIPT_DST = APPDATA_BROTATO / "brotato_ai_bridge.gd"
OVERRIDE_CFG = ROOT / "Brotato" / "override.cfg"


def main() -> None:
    APPDATA_BROTATO.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MOD_SCRIPT, USER_SCRIPT_DST)
    print(f"Installed script -> {USER_SCRIPT_DST}")

    cfg = '[autoload]\n\nBrotatoAIBridge="*user://brotato_ai_bridge.gd"\n'
    OVERRIDE_CFG.write_text(cfg, encoding="utf-8")
    print(f"Wrote Godot autoload config -> {OVERRIDE_CFG}")


if __name__ == "__main__":
    main()
