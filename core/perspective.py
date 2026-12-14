# -*- coding: utf-8 -*-
"""
射影変換（台形補正）および出力解像度計算モジュール。

斜め撮影された方向幕の4隅座標（元画像の実ピクセル座標）を受け取り、
指定された実寸(mm)とDPIから出力サイズを算出して歪みのない長方形に展開する。
"""

from __future__ import annotations

import base64
import math
from typing import Any, Sequence

import cv2
import numpy as np

# メモリ不足を防ぐための出力画像の長辺上限（px）
MAX_OUTPUT_LONG_EDGE: int = 12000
# リアルタイムプレビュー用の長辺サイズ（px）
PREVIEW_LONG_EDGE: int = 1000
# デフォルト解像度（DPI）
DEFAULT_DPI: int = 600
# 指定可能な最大解像度（DPI）
MAX_DPI: int = 1200
# ミリメートルからインチへの変換係数（1 inch = 25.4 mm）
MM_PER_INCH: float = 25.4


def decode_image_bytes(data: bytes) -> np.ndarray:
    """
    アップロードされた画像バイト列（PNG / JPG）をBGR形式のNumPy配列にデコードする。

    Args:
        data: 画像ファイルのバイト列。

    Returns:
        OpenCV形式（BGR, uint8）の画像配列。

    Raises:
        ValueError: 空データまたは画像としてデコードできない場合。
    """
    if not data:
        raise ValueError("画像データが空です。PNGまたはJPGファイルを選択してください。")

    np_buf = np.frombuffer(data, dtype=np.uint8)
    # 透過PNG等でも3チャンネルBGRに統一して後段の射影変換・色処理で扱いやすくする
    image_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError(
            "画像を読み込めませんでした。破損していないPNGまたはJPGファイルを指定してください。"
        )
    return image_bgr


def calculate_output_pixels(
    width_mm: float,
    height_mm: float,
    dpi: int = DEFAULT_DPI,
) -> tuple[int, int, bool]:
    """
    指定された実寸(mm)とDPIから出力ピクセル数を計算する。
    長辺が MAX_OUTPUT_LONG_EDGE を超える場合は、アスペクト比を保ったまま上限内に縮小する。

    Args:
        width_mm: 出力幅（mm）。0より大きい数値。
        height_mm: 出力高さ（mm）。0より大きい数値。
        dpi: 解像度（DPI）。1以上 MAX_DPI 以下。

    Returns:
        (出力幅px, 出力高さpx, 上限クランプされたかどうかのフラグ)

    Raises:
        ValueError: 幅・高さが0以下、またはDPIが許容範囲外の場合。
    """
    if not math.isfinite(width_mm) or not math.isfinite(height_mm):
        raise ValueError("幅(mm)と高さ(mm)には有効な数値を指定してください。")
    if width_mm <= 0 or height_mm <= 0:
        raise ValueError("幅(mm)と高さ(mm)は0より大きい値を指定してください。")
    if dpi < 1 or dpi > MAX_DPI:
        raise ValueError(f"DPIは1〜{MAX_DPI}の範囲で指定してください。")

    # 仕様式: 出力ピクセル数 = mm ÷ 25.4 × dpi
    raw_w = max(1, round(width_mm / MM_PER_INCH * dpi))
    raw_h = max(1, round(height_mm / MM_PER_INCH * dpi))

    long_edge = max(raw_w, raw_h)
    if long_edge > MAX_OUTPUT_LONG_EDGE:
        scale = MAX_OUTPUT_LONG_EDGE / float(long_edge)
        clamped_w = max(1, round(raw_w * scale))
        clamped_h = max(1, round(raw_h * scale))
        return clamped_w, clamped_h, True

    return raw_w, raw_h, False


def validate_quad_points(
    points: Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """
    4隅の座標（左上・右上・右下・左下）の妥当性を検証する。
    範囲外・重複・自己交差・極小面積を検出し、安全な float32 配列を返す。

    Args:
        points: 4点 [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] の座標列。
        img_w: 元画像の幅（px）。
        img_h: 元画像の高さ（px）。

    Returns:
        shape=(4, 2), dtype=np.float32 の頂点配列。

    Raises:
        ValueError: 頂点数不足、範囲外、自己交差、凹四角形、または面積不足の場合。
    """
    if len(points) != 4:
        raise ValueError("4隅の座標は必ず4点指定してください。")

    parsed: list[tuple[float, float]] = []
    for idx, pt in enumerate(points):
        if len(pt) != 2:
            raise ValueError(f"{idx + 1}番目の座標形式が不正です。")
        x = float(pt[0])
        y = float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"{idx + 1}番目の座標に無効な数値が含まれています。")
        if x < 0 or x > img_w or y < 0 or y > img_h:
            raise ValueError(
                f"{idx + 1}番目の座標が画像範囲外です（0〜{img_w} x 0〜{img_h} の範囲内で指定してください）。"
            )
        parsed.append((x, y))

    # 連続する辺の外積符号を調べ、自己交差のない凸四角形であることを保証する
    cross_signs: list[int] = []
    for i in range(4):
        p0 = parsed[i]
        p1 = parsed[(i + 1) % 4]
        p2 = parsed[(i + 2) % 4]
        dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
        dx2, dy2 = p2[0] - p1[0], p2[1] - p1[1]
        cross = dx1 * dy2 - dy1 * dx2
        if abs(cross) < 1e-3:
            raise ValueError(
                "4隅の座標が一直線上に並んでいるか重なっています。四角形になるよう配置してください。"
            )
        cross_signs.append(1 if cross > 0 else -1)

    if len(set(cross_signs)) != 1:
        raise ValueError(
            "4隅の座標が交差しているか凹形状になっています。左上・右上・右下・左下の順に外側へ配置してください。"
        )

    # シューレースの公式で四角形の面積（px²）を計算し、極端に小さい選択を拒否する
    area = 0.0
    for i in range(4):
        x1, y1 = parsed[i]
        x2, y2 = parsed[(i + 1) % 4]
        area += x1 * y2 - x2 * y1
    area = abs(area) * 0.5
    if area < 16.0:
        raise ValueError("選択された領域が小さすぎます。もう少し広い範囲を指定してください。")

    return np.array(parsed, dtype=np.float32)


def check_resolution_warning(
    src_pts: np.ndarray,
    target_w: int,
    target_h: int,
) -> dict[str, Any]:
    """
    元画像の切り出し領域のピクセル解像度が、目標出力ピクセル数に対して不足していないか確認する。

    Args:
        src_pts: 検証済みの4隅座標（左上・右上・右下・左下）。
        target_w: 目標出力幅（px）。
        target_h: 目標出力高さ（px）。

    Returns:
        解像度チェック結果の辞書（insufficient, src_width_px, src_height_px, message）。
    """
    # 上辺・下辺から横方向の切り出し元ピクセル数を見積もる
    top_w = float(np.linalg.norm(src_pts[1] - src_pts[0]))
    bottom_w = float(np.linalg.norm(src_pts[2] - src_pts[3]))
    src_w = round(max(top_w, bottom_w))

    # 左辺・右辺から縦方向の切り出し元ピクセル数を見積もる
    left_h = float(np.linalg.norm(src_pts[3] - src_pts[0]))
    right_h = float(np.linalg.norm(src_pts[2] - src_pts[1]))
    src_h = round(max(left_h, right_h))

    insufficient = src_w < target_w or src_h < target_h
    message = ""
    if insufficient:
        message = (
            f"解像度不足の警告: 切り出し元の解像度（約 {src_w} × {src_h} px）が、"
            f"出力に必要な解像度（{target_w} × {target_h} px）より小さいため、"
            "拡大補間により文字がぼやける可能性があります。"
        )

    return {
        "insufficient": insufficient,
        "src_width_px": src_w,
        "src_height_px": src_h,
        "message": message,
    }


def warp_perspective_image(
    image_bgr: np.ndarray,
    points: Sequence[Sequence[float]],
    width_mm: float,
    height_mm: float,
    dpi: int = DEFAULT_DPI,
    preview: bool = True,
    min_long_edge: int | None = None,
) -> dict[str, Any]:
    """
    4隅の座標から射影変換（台形補正）を行い、指定サイズ・DPIに応じた画像を生成する。

    Args:
        image_bgr: 元画像（OpenCV BGR配列）。
        points: 元画像実ピクセル座標での4隅（左上・右上・右下・左下）。
        width_mm: 出力幅（mm）。
        height_mm: 出力高さ（mm）。
        dpi: 出力DPI。
        preview: True の場合、Nゲージ極小サイズでも文字が潰れないよう長辺 PREVIEW_LONG_EDGE (1000px) で返す。
        min_long_edge: 最終出力時に最低限確保する長辺ピクセル数（Nゲージ等の極小mm出力時の文字潰れ防止）。

    Returns:
        補正後画像配列とサイズ・警告メタデータを含む辞書。
    """
    img_h, img_w = image_bgr.shape[:2]
    src_pts = validate_quad_points(points, img_w, img_h)
    target_w, target_h, clamped = calculate_output_pixels(width_mm, height_mm, dpi)
    resolution_warning = check_resolution_warning(src_pts, target_w, target_h)

    # プレビュー時はNゲージ等の極小mm設定でも文字が潰れないよう常に長辺 1000px 基準で生成する
    long_edge = max(target_w, target_h)
    if preview:
        scale = PREVIEW_LONG_EDGE / float(long_edge)
        out_w = max(1, round(target_w * scale))
        out_h = max(1, round(target_h * scale))
    elif min_long_edge is not None and long_edge < min_long_edge:
        scale = float(min_long_edge) / float(long_edge)
        out_w = max(1, round(target_w * scale))
        out_h = max(1, round(target_h * scale))
    else:
        out_w, out_h = target_w, target_h

    # 変換先の4隅（左上→右上→右下→左下）
    dst_pts = np.array(
        [
            [0.0, 0.0],
            [float(out_w - 1), 0.0],
            [float(out_w - 1), float(out_h - 1)],
            [0.0, float(out_h - 1)],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    # 細部のエッジをシャープかつ滑らかに保つため INTER_LANCZOS4 を採用
    warped_bgr = cv2.warpPerspective(
        image_bgr,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return {
        "image_bgr": warped_bgr,
        "source_width_px": img_w,
        "source_height_px": img_h,
        "target_width_px": target_w,
        "target_height_px": target_h,
        "output_width_px": out_w,
        "output_height_px": out_h,
        "clamped": clamped,
        "resolution_warning": resolution_warning,
    }


def encode_png_base64(image_bgr: np.ndarray, compression: int = 3) -> str:
    """
    OpenCV BGR画像をPNGエンコードし、ブラウザ表示用の Data URL 文字列に変換する。

    Args:
        image_bgr: OpenCV BGR画像配列。
        compression: PNG圧縮レベル（0〜9、デフォルト3）。

    Returns:
        "data:image/png;base64,..." 形式の文字列。
    """
    success, encoded = cv2.imencode(
        ".png", image_bgr, [cv2.IMWRITE_PNG_COMPRESSION, int(compression)]
    )
    if not success:
        raise ValueError("補正後画像のPNGエンコードに失敗しました。")
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"
