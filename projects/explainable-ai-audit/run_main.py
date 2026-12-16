#!/usr/bin/env python3
"""
Script wrapper para ejecutar main.py correctamente.
Configura el PYTHONPATH automáticamente.
"""

import os
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.absolute()


def main():
    sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(PROJECT_ROOT)

    print(f"✓ Directorio de trabajo: {os.getcwd()}")
    print(f"✓ PYTHONPATH configurado: {sys.path[0]}")
    print()

    try:
        from main import XAIAuditPipeline

        print("=" * 80)
        print("🚀 Ejecutando Pipeline XAI")
        print("=" * 80)
        print()

        pipeline = XAIAuditPipeline("config/config.yaml")
        pipeline.run()

        print("\n" + "=" * 80)
        print("✅ PIPELINE COMPLETADO EXITOSAMENTE")
        print("=" * 80)
    except Exception as e:
        print(f"❌ Error: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
