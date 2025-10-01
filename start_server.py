#!/usr/bin/env python3
"""
Quick start script for FineTuner API server.
Provides convenient development and production startup options.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path


def check_requirements():
    """Check if required packages are installed"""
    try:
        import fastapi
        import uvicorn
        import transformers
        import torch
        print("✓ All required packages are installed")
        return True
    except ImportError as e:
        print(f"✗ Missing required package: {e}")
        print("\nPlease run: pip install -r requirements.txt")
        return False


def ensure_directories():
    """Ensure required directories exist"""
    directories = ["jobs", "models", "data", "examples"]
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
    print("✓ Required directories created")


def run_server(host="0.0.0.0", port=8000, reload=True, workers=1, log_level="info"):
    """
    Start the FastAPI server with uvicorn.

    Args:
        host: Server host
        port: Server port
        reload: Enable auto-reload (development)
        workers: Number of worker processes (production)
        log_level: Logging level
    """
    ensure_directories()

    cmd = [
        "uvicorn",
        "app.main:app",
        f"--host={host}",
        f"--port={port}",
        f"--log-level={log_level}"
    ]

    if reload:
        cmd.append("--reload")
        print(f"\n🚀 Starting FineTuner API in DEVELOPMENT mode")
        print(f"   Host: {host}")
        print(f"   Port: {port}")
        print(f"   Auto-reload: enabled")
    else:
        cmd.append(f"--workers={workers}")
        print(f"\n🚀 Starting FineTuner API in PRODUCTION mode")
        print(f"   Host: {host}")
        print(f"   Port: {port}")
        print(f"   Workers: {workers}")

    print(f"\n📖 Documentation:")
    print(f"   - Swagger UI: http://localhost:{port}/docs")
    print(f"   - ReDoc: http://localhost:{port}/redoc")
    print(f"   - API Root: http://localhost:{port}/")
    print(f"\n⚡ Server starting...\n")

    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped by user")
        sys.exit(0)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="FineTuner API Server Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Development mode (auto-reload)
  python start_server.py

  # Production mode (multiple workers)
  python start_server.py --prod --workers 4

  # Custom host and port
  python start_server.py --host 127.0.0.1 --port 5000

  # Quiet mode
  python start_server.py --log-level warning
        """
    )

    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Server host (default: 0.0.0.0)"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port (default: 8000)"
    )

    parser.add_argument(
        "--prod",
        action="store_true",
        help="Production mode (disable auto-reload, enable workers)"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of worker processes in production mode (default: 4)"
    )

    parser.add_argument(
        "--log-level",
        choices=["critical", "error", "warning", "info", "debug"],
        default="info",
        help="Logging level (default: info)"
    )

    parser.add_argument(
        "--skip-checks",
        action="store_true",
        help="Skip requirement checks (not recommended)"
    )

    args = parser.parse_args()

    # Print banner
    print("=" * 70)
    print("  _____ _            _____                     ")
    print(" |  ___(_)_ __   ___|_   _|   _ _ __   ___ _ __ ")
    print(" | |_  | | '_ \\ / _ \\ | || | | | '_ \\ / _ \\ '__|")
    print(" |  _| | | | | |  __/ | || |_| | | | |  __/ |   ")
    print(" |_|   |_|_| |_|\\___| |_| \\__,_|_| |_|\\___|_|   ")
    print()
    print("  Production-Grade FastAPI Server for ML Fine-Tuning")
    print("=" * 70)

    # Check requirements
    if not args.skip_checks:
        if not check_requirements():
            sys.exit(1)

    # Run server
    run_server(
        host=args.host,
        port=args.port,
        reload=not args.prod,
        workers=args.workers if args.prod else 1,
        log_level=args.log_level
    )


if __name__ == "__main__":
    main()
