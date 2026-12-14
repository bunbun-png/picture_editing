# -*- coding: utf-8 -*-
"""
方向幕ステッカー・インレタ生成ツール 配布用ランチャー（PyInstaller .exe エントリポイント）。

起動時に空きポートで FastAPI/Uvicorn サーバーを立ち上げ、既定のブラウザでUIを自動起動する。
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import traceback
import webbrowser

import uvicorn


def _find_available_port(start_port: int = 8000, max_tries: int = 21) -> int:
    """127.0.0.1 上で使用可能な空きポートを start_port から順に探索して返す。"""
    for candidate in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", candidate)) != 0:
                return candidate
    raise RuntimeError(
        f"ポート {start_port}〜{start_port + max_tries - 1} がすべて使用中のため起動できませんでした。"
    )


def _wait_and_open_browser(host: str, port: int, timeout_sec: float = 15.0) -> None:
    """サーバーがリッスンを開始するまで待機してからブラウザを開く。"""
    deadline = time.monotonic() + timeout_sec
    url = f"http://{host}:{port}/"
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.3)
            if sock.connect_ex((host, port)) == 0:
                try:
                    webbrowser.open(url)
                except Exception:
                    pass
                return
        time.sleep(0.2)


def main() -> int:
    parser = argparse.ArgumentParser(description="方向幕ステッカー・インレタ生成ツール")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="待ち受けポート番号（省略時は 8000 から空きポートを自動選択）",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="起動時にブラウザを自動で開かない",
    )
    args = parser.parse_args()

    no_browser = args.no_browser or (
        os.environ.get("DIRECTION_SIGN_NO_BROWSER", "").strip() == "1"
    )

    try:
        from app import BASE_DIR, OUTPUT_DIR, PARTS_DIR, app as fastapi_app

        host = "127.0.0.1"
        port = args.port if args.port is not None else _find_available_port(8000, 21)
        url = f"http://{host}:{port}/"

        print("=" * 60)
        print("  方向幕ステッカー・インレタ生成ツール")
        print("=" * 60)
        print(f"アクセスURL      : {url}")
        print(f"パーツ保存先     : {PARTS_DIR}")
        print(f"PDF/SVG出力先    : {OUTPUT_DIR}")
        print(f"画像検索フォルダ : {BASE_DIR}")
        print("終了方法         : Ctrl+C またはこのウィンドウを閉じてください。")
        print("=" * 60)
        sys.stdout.flush()

        if not no_browser:
            threading.Thread(
                target=_wait_and_open_browser,
                args=(host, port),
                daemon=True,
            ).start()

        uvicorn.run(fastapi_app, host=host, port=port, log_level="warning")
        return 0
    except KeyboardInterrupt:
        print("\nツールを終了しました。")
        return 0
    except Exception:
        print("\nエラーが発生したためツールを終了します：")
        traceback.print_exc()
        if not no_browser:
            try:
                input("\nEnterキーを押すとウィンドウを閉じます...")
            except EOFError:
                pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
