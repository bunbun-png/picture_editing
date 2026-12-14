# -*- coding: utf-8 -*-
"""
テカリ除去・色クレンジング処理モジュール（Phase 2）。

斜め撮影・照明ムラ・光沢反射のある方向幕画像に対し、
1) 元色補正モード（Lab空間での照明ムラ除算正規化 + CLAHEコントラスト強調）
2) ベタ色リカラーモード（スポイト指定色とのLab色距離による種別色抽出 + 明度しきい値による黒地/白文字分離 + ノイズ除去）
を提供する。生成した各色2値マスクは Phase 3 のSVGベクター化でも再利用する。
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

import cv2
import numpy as np

# 仕様書で定義されたスライダー初期値と許容範囲
DEFAULT_BW_THRESHOLD: int = 128
MIN_BW_THRESHOLD: int = 0
MAX_BW_THRESHOLD: int = 255

DEFAULT_COLOR_DISTANCE_THRESHOLD: int = 60
MIN_COLOR_DISTANCE_THRESHOLD: int = 0
MAX_COLOR_DISTANCE_THRESHOLD: int = 255

DEFAULT_DENOISE_STRENGTH: int = 1
MIN_DENOISE_STRENGTH: int = 0
MAX_DENOISE_STRENGTH: int = 5

DEFAULT_EDGE_SMOOTH: int = 1
MIN_EDGE_SMOOTH: int = 0
MAX_EDGE_SMOOTH: int = 5

DEFAULT_EDGE_TRIM_PX: int = 0
MIN_EDGE_TRIM_PX: int = 0
MAX_EDGE_TRIM_PX: int = 10

MIN_EDGE_ADJUST_PX: float = -2.0
MAX_EDGE_ADJUST_PX: float = 2.0

# 色分離前に Lanczos4 でアップスケールするスーパーサンプリング長辺サイズ（px）
SUPERSAMPLE_LONG_EDGE: int = 3000

# 再着色時のデフォルトHEXカラー
DEFAULT_BLACK_HEX: str = "#000000"
DEFAULT_WHITE_HEX: str = "#FFFFFF"
DEFAULT_TYPE_HEX: str = "#E60012"

# 描画方式のデフォルト値と丸ペン整形（円形モルフォロジー）用定数
DEFAULT_RENDER_MODE: str = "round_pen"
DEFAULT_ROUND_PEN_K: float = 0.60
MIN_ROUND_PEN_K: float = 0.30
MAX_ROUND_PEN_K: float = 0.95
DEFAULT_ROUND_PEN_CLOSE: float = 0.00
MIN_ROUND_PEN_CLOSE: float = 0.00
MAX_ROUND_PEN_CLOSE: float = 0.60

# 白領域の抽出方式 ("hsv": 明度V＋無彩色S, "blue_channel": RGB Bチャンネル, "luminance": 従来Lab明度)
DEFAULT_WHITE_DETECT_MODE: str = "hsv"
DEFAULT_WHITE_MAX_SATURATION: int = 70

# ラベルマップ用の内部クラスID（0:黒地, 1:白文字, 2以降:種別色1, 3:種別色2 ...）
LABEL_BLACK: int = 0
LABEL_WHITE: int = 1
LABEL_TYPE: int = 2
LABEL_TYPE_BASE: int = 2

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def parse_hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    """
    #RRGGBB 形式のカラー文字列を検証し、OpenCV用の (B, G, R) タプルへ変換する。

    Args:
        hex_str: "#RRGGBB" 形式の文字列。

    Returns:
        (B, G, R) 各0〜255の整数タプル。

    Raises:
        ValueError: 形式が不正な場合。
    """
    cleaned = (hex_str or "").strip()
    if not _HEX_COLOR_RE.match(cleaned):
        raise ValueError(
            f"色コード「{hex_str}」の形式が不正です。#RRGGBB（例: #E60012）形式で指定してください。"
        )
    r = int(cleaned[1:3], 16)
    g = int(cleaned[3:5], 16)
    b = int(cleaned[5:7], 16)
    return (b, g, r)


def _validate_rgb_tuple(picked_rgb: Sequence[int] | None) -> tuple[int, int, int] | None:
    """スポイト指定色 [R, G, B] を検証し、正規化済みタプルを返す。"""
    if picked_rgb is None:
        return None
    if len(picked_rgb) != 3:
        raise ValueError("スポイト指定色（picked_rgb）は [R, G, B] の3要素で指定してください。")
    rgb_tuple = (int(picked_rgb[0]), int(picked_rgb[1]), int(picked_rgb[2]))
    for ch in rgb_tuple:
        if ch < 0 or ch > 255:
            raise ValueError("スポイト指定色（picked_rgb）の各成分は 0〜255 の範囲で指定してください。")
    return rgb_tuple


def _validate_cleanse_params(
    mode: str,
    bw_threshold: int,
    color_distance_threshold: int,
    denoise_strength: int,
    edge_smooth: int,
    edge_trim_px: int,
    white_edge_adjust: float,
    type1_edge_adjust: float,
    type2_edge_adjust: float,
    picked_rgb: Sequence[int] | None,
) -> tuple[int, int, int] | None:
    """クレンジングAPIの入力パラメータを検証し、必要なら正規化済みRGBタプルを返す。"""
    if mode not in ("original", "recolor"):
        raise ValueError("クレンジングモードは 'original' または 'recolor' を指定してください。")

    if not (MIN_BW_THRESHOLD <= bw_threshold <= MAX_BW_THRESHOLD):
        raise ValueError(
            f"白黒しきい値は {MIN_BW_THRESHOLD}〜{MAX_BW_THRESHOLD} の範囲で指定してください。"
        )
    if not (MIN_COLOR_DISTANCE_THRESHOLD <= color_distance_threshold <= MAX_COLOR_DISTANCE_THRESHOLD):
        raise ValueError(
            f"彩度 / Lab色距離しきい値は {MIN_COLOR_DISTANCE_THRESHOLD}〜{MAX_COLOR_DISTANCE_THRESHOLD} の範囲で指定してください。"
        )
    if not (MIN_DENOISE_STRENGTH <= denoise_strength <= MAX_DENOISE_STRENGTH):
        raise ValueError(
            f"ノイズ除去強度は {MIN_DENOISE_STRENGTH}〜{MAX_DENOISE_STRENGTH} の範囲で指定してください。"
        )
    if not (MIN_EDGE_SMOOTH <= edge_smooth <= MAX_EDGE_SMOOTH):
        raise ValueError(
            f"輪郭なめらかさは {MIN_EDGE_SMOOTH}〜{MAX_EDGE_SMOOTH} の範囲で指定してください。"
        )
    if not (MIN_EDGE_TRIM_PX <= edge_trim_px <= MAX_EDGE_TRIM_PX):
        raise ValueError(
            f"外周トリミングは {MIN_EDGE_TRIM_PX}〜{MAX_EDGE_TRIM_PX} px の範囲で指定してください。"
        )
    for label, adj in (
        ("白文字太さ微調整", white_edge_adjust),
        ("種別色1太さ微調整", type1_edge_adjust),
        ("種別色2太さ微調整", type2_edge_adjust),
    ):
        if adj < MIN_EDGE_ADJUST_PX or adj > MAX_EDGE_ADJUST_PX:
            raise ValueError(
                f"{label}は {MIN_EDGE_ADJUST_PX:+.1f}〜{MAX_EDGE_ADJUST_PX:+.1f} px の範囲で指定してください。"
            )

    return _validate_rgb_tuple(picked_rgb)


def _estimate_glare_removed_l(
    l_ch: np.ndarray,
    chroma: np.ndarray | None = None,
) -> np.ndarray:
    """
    Lab空間の明度チャンネル(L)から照明ムラ・光沢テカリ成分を除去した正規化済みL(uint8)を返す。

    - 暗地方向幕（黒地が中心）の場合: モルフォロジー・オープニングで白文字を除いた
      背景の光沢テカリ包絡線を推定して差し引くことで、黒地の白飛びを抑えつつ白文字を残す。
      有彩色マスク(chroma > 15)を除外して推定することで、オレンジや赤等の種別色領域が
      暗く潰れるのを防ぐ。
    - 明地方向幕（白地が中心）の場合: モルフォロジー・クロージングで照明ムラを推定し、
      除算正規化で影や暗部ムラを均一化する。
    """
    h, w = l_ch.shape[:2]
    long_edge = max(h, w)
    # 3000px 等の高解像度時でも処理速度とカーネル比率を一定に保つため、背景照明面は長辺800px基準で推定する
    work_limit = 800
    if long_edge > work_limit:
        bg_scale = float(work_limit) / float(long_edge)
        bg_w = max(32, int(round(w * bg_scale)))
        bg_h = max(32, int(round(h * bg_scale)))
        l_small = cv2.resize(l_ch, (bg_w, bg_h), interpolation=cv2.INTER_AREA)
        chroma_small = (
            cv2.resize(chroma, (bg_w, bg_h), interpolation=cv2.INTER_AREA)
            if chroma is not None
            else None
        )
    else:
        bg_w, bg_h = w, h
        l_small = l_ch
        chroma_small = chroma

    short_small = min(bg_h, bg_w)
    ksize = max(31, min(151, int(round(short_small * 0.22))))
    if ksize % 2 == 0:
        ksize += 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    blur_sigma = max(10.0, ksize * 0.35)
    l_float = l_ch.astype(np.float32)

    if float(np.median(l_small)) <= 160.0:
        # 暗地ベース: 有彩色（種別色）および純白領域（L >= 185）を除いた領域から黒地の光沢面のみを推定する
        exclude = np.zeros_like(l_small, dtype=bool)
        if chroma_small is not None:
            exclude |= chroma_small > 15.0
        exclude |= l_small >= 185
        l_for_dark = np.where(exclude, 0, l_small).astype(np.uint8)
        bg_dark = cv2.morphologyEx(l_for_dark, cv2.MORPH_OPEN, kernel)
        bg_smooth_small = cv2.GaussianBlur(
            bg_dark.astype(np.float32), (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma
        )
        bg_smooth = (
            cv2.resize(bg_smooth_small, (w, h), interpolation=cv2.INTER_LINEAR)
            if (bg_w != w or bg_h != h)
            else bg_smooth_small
        )
        bg_sub = np.minimum(bg_smooth, 200.0) * 0.95
        denom = np.maximum(255.0 - bg_sub, 55.0)
        l_clean = np.clip((l_float - bg_sub) / denom * 255.0, 0.0, 255.0)
    else:
        # 明地ベース: 文字を埋めた照明ムラ面を推定し、除算正規化で影を補正
        bg_light = cv2.morphologyEx(l_small, cv2.MORPH_CLOSE, kernel)
        bg_smooth_small = cv2.GaussianBlur(
            bg_light.astype(np.float32), (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma
        )
        bg_smooth = (
            cv2.resize(bg_smooth_small, (w, h), interpolation=cv2.INTER_LINEAR)
            if (bg_w != w or bg_h != h)
            else bg_smooth_small
        )
        ref_level = max(float(np.percentile(bg_smooth, 95)), 180.0)
        bg_safe = np.maximum(bg_smooth, ref_level * 0.45)
        l_clean = np.clip((l_float / bg_safe) * ref_level, 0.0, 255.0)

    return l_clean.astype(np.uint8)


def normalize_illumination_and_contrast(image_bgr: np.ndarray) -> np.ndarray:
    """
    元色補正モードのコア処理:
    1) Lab色空間の明度チャンネル(L)に対し、背景明度に応じたテカリ・照明ムラ除去を適用する。
    2) 色味チャンネル(a, b)は保持したまま、Lに対して穏やかなCLAHEを適用してコントラストを整える。

    Args:
        image_bgr: 入力画像（OpenCV BGR, uint8）。

    Returns:
        照明ムラ補正・コントラスト強調済みのBGR画像（uint8）。
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("入力画像が空のため、テカリ除去処理を実行できません。")

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    chroma = np.hypot(a_ch.astype(np.float32) - 128.0, b_ch.astype(np.float32) - 128.0)

    l_clean = _estimate_glare_removed_l(l_ch, chroma=chroma)

    # 暗部の光沢ノイズを持ち上げすぎない穏やかなCLAHEで局所コントラストを強調
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_clean)

    enhanced_lab = cv2.merge([l_enhanced, a_ch, b_ch])
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def _apply_trim_edge(image_bgr: np.ndarray, edge_trim_px: int) -> np.ndarray:
    """
    外周の白いゴミや歪みを除去するため、1000px基準で上下左右を edge_trim_px 分だけ切り落とし、
    Lanczos4補間で元の画像サイズへ戻す。
    """
    if edge_trim_px <= 0:
        return image_bgr
    h, w = image_bgr.shape[:2]
    scale = float(max(h, w)) / 1000.0
    trim = max(1, int(round(float(edge_trim_px) * scale)))
    # 画像が極端に小さくて切り落とせない場合は安全にスキップ
    if trim * 2 >= min(h, w) - 4:
        return image_bgr
    cropped = image_bgr[trim : h - trim, trim : w - trim]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LANCZOS4)


def _detect_split_x(label_hi: np.ndarray, primary_type_label: int) -> int | None:
    """
    種別色背景（左側）と黒地背景（右側）の境界X座標を自動検出する。
    文字の影響を避けるため、上下12%の余白帯を重視して列ごとのスコアが最大となる分割位置を返す。
    """
    hi_h, hi_w = label_hi.shape[:2]
    band_h = max(2, int(round(hi_h * 0.12)))
    top_band = label_hi[:band_h, :]
    bot_band = label_hi[hi_h - band_h :, :]
    bands = np.vstack([top_band, bot_band])

    # 全種別色（枠文字除く）と黒地の割合を列ごとに集計（余白帯の重みを3倍）
    type_col = (
        np.mean(bands == primary_type_label, axis=0) * 3.0
        + np.mean(label_hi == primary_type_label, axis=0)
    )
    black_col = (
        np.mean(bands == LABEL_BLACK, axis=0) * 3.0
        + np.mean(label_hi == LABEL_BLACK, axis=0)
    )

    if np.sum(type_col) < 5.0 or np.sum(black_col) < 5.0:
        return None

    # 左が種別色・右が黒地となる累積スコア S(x) = sum_{i<x}(type_i - black_i) を最大化
    diff = type_col - black_col
    cumsum = np.concatenate([[0.0], np.cumsum(diff)])
    x_min = max(1, int(round(hi_w * 0.15)))
    x_max = min(hi_w - 1, int(round(hi_w * 0.75)))
    if x_max <= x_min:
        return None

    best_rel = int(np.argmax(cumsum[x_min : x_max + 1]))
    return x_min + best_rel


def _draw_rounded_rect_mask(
    h: int,
    w: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    radius: int,
    thickness: int = -1,
) -> np.ndarray:
    """
    完全対称な角丸矩形（塗りつぶしまたは中空枠線）の2値マスク（uint8 0/255）を描画する。
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    bw = x1 - x0
    bh = y1 - y0
    if bw <= 4 or bh <= 4:
        return mask

    raw_r = int(radius)
    if raw_r <= 0:
        if thickness <= 0:
            cv2.rectangle(mask, (x0, y0), (x1, y1), 255, thickness=-1)
            return mask
        t = max(2, min(int(thickness), bw // 4, bh // 4))
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, thickness=-1)
        cv2.rectangle(mask, (x0 + t, y0 + t), (x1 - t, y1 - t), 0, thickness=-1)
        return mask

    r = max(1, min(raw_r, bw // 2 - 1, bh // 2 - 1))

    if thickness <= 0:
        # 塗りつぶし角丸矩形: 中央縦長矩形 + 横長矩形 + 4隅の円
        cv2.rectangle(mask, (x0 + r, y0), (x1 - r, y1), 255, thickness=-1)
        cv2.rectangle(mask, (x0, y0 + r), (x1, y1 - r), 255, thickness=-1)
        for cx, cy in (
            (x0 + r, y0 + r),
            (x1 - r, y0 + r),
            (x0 + r, y1 - r),
            (x1 - r, y1 - r),
        ):
            cv2.circle(mask, (cx, cy), r, 255, thickness=-1)
        return mask

    # 中空の角丸枠線: 外側角丸矩形から内側角丸矩形を減算して均一太さの対称枠を作る
    t = max(2, min(int(thickness), bw // 4, bh // 4))
    outer = _draw_rounded_rect_mask(h, w, x0, y0, x1, y1, r, thickness=-1)
    inner = _draw_rounded_rect_mask(
        h,
        w,
        x0 + t,
        y0 + t,
        x1 - t,
        y1 - t,
        max(0, r - t),
        thickness=-1,
    )
    return cv2.subtract(outer, inner)


def _estimate_corner_radius(white_roi: np.ndarray) -> int:
    """
    外接矩形内の白マスクから4隅の丸み（角丸半径）を推定する。
    矩形角から斜め内側に初めて白画素へ到達する距離 D = r * (sqrt(2) - 1) から逆算する。
    """
    bh, bw = white_roi.shape[:2]
    min_side = min(bh, bw)
    max_scan = max(4, min(min_side // 2, int(round(min_side * 0.35))))
    sqrt2_m1 = math.sqrt(2.0) - 1.0

    # 矩形が塗りつぶされた外接領域として4隅の対角距離を計測
    radii: list[float] = []
    for y_dir, x_dir, sy, sx in (
        (1, 1, 0, 0),
        (1, -1, 0, bw - 1),
        (-1, 1, bh - 1, 0),
        (-1, -1, bh - 1, bw - 1),
    ):
        found = None
        for step in range(max_scan):
            yy = sy + y_dir * step
            xx = sx + x_dir * step
            if 0 <= yy < bh and 0 <= xx < bw and white_roi[yy, xx] > 0:
                found = step * math.sqrt(2.0)
                break
        if found is not None and found > 1.0:
            radii.append(found / sqrt2_m1)

    if radii:
        est = float(np.median(radii))
    else:
        est = min_side * 0.14
    return max(int(round(min_side * 0.06)), min(int(round(min_side * 0.28)), int(round(est))))


def _apply_geometric_cleanup(
    label_hi: np.ndarray,
    paint_types: Sequence[dict[str, Any]],
    straight_split: bool,
    split_x_ratio: float | None,
    redraw_rounded_box: bool,
) -> tuple[np.ndarray, float | None]:
    """
    幾何学クリーンアップを実行する:
    1) straight_split=True: 種別色エリアと黒地エリアの境界を完全な垂直直線で再分割する。
    2) redraw_rounded_box=True: 種別側の白い角丸四角形を対称な幾何学図形として描き直し、
       内側の文字マスクをその上に合成する。
    """
    if not paint_types:
        return label_hi, None

    hi_h, hi_w = label_hi.shape[:2]
    # 面積が最大の種別色を主背景色として特定する（通常は種別色1）
    best_type_label = paint_types[0]["label_id"]
    best_count = -1
    for tspec in paint_types:
        cnt = int(np.count_nonzero(label_hi == tspec["label_id"]))
        if cnt > best_count:
            best_count = cnt
            best_type_label = tspec["label_id"]
    if best_count <= 0:
        return label_hi, None

    # 分割X座標の決定（手動比率または自動検出）
    split_x: int | None = None
    if split_x_ratio is not None and split_x_ratio > 0.0:
        if split_x_ratio < 0.05 or split_x_ratio > 0.95:
            raise ValueError("境界X位置は 0.05〜0.95（5%〜95%）の範囲で指定してください。")
        split_x = max(1, min(hi_w - 1, int(round(float(split_x_ratio) * hi_w))))
    else:
        split_x = _detect_split_x(label_hi, best_type_label)

    detected_ratio = round(float(split_x) / float(hi_w), 4) if split_x is not None else None

    # 1. 背景2分割の完全垂直直線化
    if straight_split and split_x is not None:
        left_slice = label_hi[:, :split_x]
        # 左側の境目・フチに紛れた黒地画素を主種別色で塗り直す
        left_slice[left_slice == LABEL_BLACK] = best_type_label

        right_slice = label_hi[:, split_x:]
        # 右側の境目にわずかに食み出た種別色画素を黒地で塗り直す
        right_slice[right_slice >= LABEL_TYPE_BASE] = LABEL_BLACK

    # 2. 種別を囲む白い角丸四角形の完全対称再描画
    if redraw_rounded_box:
        # 探索範囲: split_x があれば左側全体、無ければ主種別色の外接X範囲
        if split_x is not None:
            search_x1 = split_x
        else:
            ys_t, xs_t = np.where(label_hi == best_type_label)
            search_x1 = int(xs_t.max()) + 1 if xs_t.size > 0 else hi_w // 2

        white_left = (label_hi[:, :search_x1] == LABEL_WHITE).astype(np.uint8)
        n_w, w_labels, w_stats, _ = cv2.connectedComponentsWithStats(white_left, connectivity=8)
        if n_w > 1:
            # 面積が最大の白連結成分（外周フチの細い白線を避けるため、種別エリアの3%以上を対象）
            min_box_area = float(hi_h * search_x1) * 0.03
            best_cid = -1
            best_area = 0.0
            for cid in range(1, n_w):
                area = float(w_stats[cid, cv2.CC_STAT_AREA])
                cw_box = int(w_stats[cid, cv2.CC_STAT_WIDTH])
                ch_box = int(w_stats[cid, cv2.CC_STAT_HEIGHT])
                # 画面端の極細線（縦長すぎる・横長すぎる）を除外
                if area > best_area and area >= min_box_area and cw_box >= 20 and ch_box >= 20:
                    best_area = area
                    best_cid = cid

            if best_cid >= 0:
                bx = int(w_stats[best_cid, cv2.CC_STAT_LEFT])
                by = int(w_stats[best_cid, cv2.CC_STAT_TOP])
                bw = int(w_stats[best_cid, cv2.CC_STAT_WIDTH])
                bh = int(w_stats[best_cid, cv2.CC_STAT_HEIGHT])
                fill_ratio = best_area / float(max(1, bw * bh))

                # 枠内の文字を含めた塗りつぶし率を調べるため、外輪郭を塗りつぶした領域でも判定する
                comp_mask = (w_labels[by : by + bh, bx : bx + bw] == best_cid).astype(np.uint8)
                filled_comp = np.zeros_like(comp_mask)
                contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cv2.drawContours(filled_comp, contours, -1, 1, thickness=cv2.FILLED)

                radius = _estimate_corner_radius(filled_comp)

                if fill_ratio >= 0.35:
                    # 塗りつぶし角丸白枠（通勤特急・通特など）
                    # 元の白枠の内側にある種別色文字（外周に接していない連結成分）を退避
                    roi_labels = label_hi[by : by + bh, bx : bx + bw].copy()
                    inner_text_mask = np.zeros((bh, bw), dtype=np.uint8)
                    inner_text_labels = np.zeros((bh, bw), dtype=np.uint8)

                    type_in_roi = (roi_labels >= LABEL_TYPE_BASE).astype(np.uint8)
                    n_ti, ti_labels, ti_stats, _ = cv2.connectedComponentsWithStats(type_in_roi, connectivity=8)
                    for tid in range(1, n_ti):
                        tx0 = int(ti_stats[tid, cv2.CC_STAT_LEFT])
                        ty0 = int(ti_stats[tid, cv2.CC_STAT_TOP])
                        tw = int(ti_stats[tid, cv2.CC_STAT_WIDTH])
                        th = int(ti_stats[tid, cv2.CC_STAT_HEIGHT])
                        # 外接矩形の外周1pxに接しているものは外側の種別背景、接していないものが文字・ピリオド
                        if tx0 > 1 and ty0 > 1 and (tx0 + tw) < (bw - 1) and (ty0 + th) < (bh - 1):
                            t_sub = ti_labels == tid
                            inner_text_mask[t_sub] = 1
                            inner_text_labels[t_sub] = roi_labels[t_sub]

                    # 旧の歪んだ白枠（とその周辺2pxの白欠片）を主種別色で一旦クリアしてから対称角丸白枠を描画
                    pad = max(2, int(round(min(bw, bh) * 0.01)))
                    cx0 = max(0, bx - pad)
                    cy0 = max(0, by - pad)
                    cx1 = min(search_x1, bx + bw + pad)
                    cy1 = min(hi_h, by + bh + pad)
                    clear_roi = label_hi[cy0:cy1, cx0:cx1]
                    clear_roi[clear_roi == LABEL_WHITE] = best_type_label

                    clean_box = _draw_rounded_rect_mask(hi_h, hi_w, bx, by, bx + bw - 1, by + bh - 1, radius, thickness=-1)
                    label_hi[clean_box > 0] = LABEL_WHITE
                    # 退避していた文字（「通勤特急」「COM.EXP.」等）を上に合成
                    text_dst = label_hi[by : by + bh, bx : bx + bw]
                    text_dst[inner_text_mask > 0] = inner_text_labels[inner_text_mask > 0]
                elif fill_ratio >= 0.05:
                    # 中空の白角丸枠線（特急など）: 枠線太さを推定して対称な中空角丸枠を再描画
                    mid_y = bh // 2
                    mid_x = bw // 2
                    row_runs = comp_mask[mid_y, :]
                    col_runs = comp_mask[:, mid_x]
                    left_t = int(np.argmin(row_runs[: max(1, bw // 4)])) if not np.all(row_runs[: max(1, bw // 4)]) else max(2, int(round(min(bw, bh) * 0.03)))
                    top_t = int(np.argmin(col_runs[: max(1, bh // 4)])) if not np.all(col_runs[: max(1, bh // 4)]) else left_t
                    stroke_t = max(3, int(round((left_t + top_t) * 0.5)))

                    # 旧枠線成分だけを主種別色で消去（内側の白文字は残す）
                    sub_w = label_hi[by : by + bh, bx : bx + bw]
                    sub_w[comp_mask > 0] = best_type_label
                    clean_stroke = _draw_rounded_rect_mask(
                        hi_h, hi_w, bx, by, bx + bw - 1, by + bh - 1, radius, thickness=stroke_t
                    )
                    label_hi[clean_stroke > 0] = LABEL_WHITE

    return label_hi, detected_ratio


def _apply_sdf_edge_adjust(
    label_hi: np.ndarray,
    num_classes: int,
    class_adjust_px: dict[int, float],
    hi_long_edge: int,
) -> np.ndarray:
    """
    各色クラスのマスクに対して符号付き距離場（SDF）を算出し、
    サブピクセル単位（-2.0px 〜 +2.0px @1000px基準）で輪郭を太らせる／細らせる。
    """
    if not any(abs(v) > 1e-4 for v in class_adjust_px.values()):
        return label_hi

    hi_h, hi_w = label_hi.shape[:2]
    scale = float(hi_long_edge) / 1000.0
    sdf_scores = np.empty((num_classes, hi_h, hi_w), dtype=np.float32)

    for cls_id in range(num_classes):
        fg = np.where(label_hi == cls_id, 255, 0).astype(np.uint8)
        if not np.any(fg):
            sdf_scores[cls_id] = -1e5
            continue
        if np.all(fg > 0):
            sdf_scores[cls_id] = 1e5
            continue
        # 内側への距離（正）と外側への距離（負）を組み合わせた符号付き距離場
        dist_in = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
        dist_out = cv2.distanceTransform(255 - fg, cv2.DIST_L2, 5)
        sdf = dist_in - dist_out
        delta_hi = float(class_adjust_px.get(cls_id, 0.0)) * scale
        # 外側の境界が +1px 膨張するには SDF + delta_hi > 0 となるようにオフセットを加える
        sdf_scores[cls_id] = sdf + delta_hi

    return np.argmax(sdf_scores, axis=0).astype(np.uint8)


def _apply_brush_strokes(
    label_hi: np.ndarray,
    brush_strokes: Sequence[dict[str, Any]],
    slot_to_label: dict[int, int],
) -> np.ndarray:
    """
    プレビューCanvas上でユーザーが描画した手動ブラシ／消しゴムのストロークを適用する。
    正規化座標 (0.0〜1.0) を基準に描画するため、プレビュー・PDF・SVGのすべてで同じ位置に反映される。
    """
    if not brush_strokes:
        return label_hi

    hi_h, hi_w = label_hi.shape[:2]
    scale = float(max(hi_h, hi_w)) / 1000.0
    base_label_hi = label_hi.copy()
    result = label_hi.copy()

    for st in brush_strokes:
        kind = str(st.get("kind") or "stroke")
        target = st["target"]
        stroke_mask = np.zeros((hi_h, hi_w), dtype=np.uint8)

        if kind == "fill_rect":
            rx0, ry0, rx1, ry1 = st["rect"]
            x0 = max(0, min(hi_w - 1, int(round(rx0 * (hi_w - 1)))))
            y0 = max(0, min(hi_h - 1, int(round(ry0 * (hi_h - 1)))))
            x1 = max(x0 + 1, min(hi_w - 1, int(round(rx1 * (hi_w - 1)))))
            y1 = max(y0 + 1, min(hi_h - 1, int(round(ry1 * (hi_h - 1)))))
            cv2.rectangle(stroke_mask, (x0, y0), (x1, y1), 255, thickness=-1)
        elif kind == "rounded_rect":
            rx0, ry0, rx1, ry1 = st["rect"]
            x0 = max(0, min(hi_w - 1, int(round(rx0 * (hi_w - 1)))))
            y0 = max(0, min(hi_h - 1, int(round(ry0 * (hi_h - 1)))))
            x1 = max(x0 + 1, min(hi_w - 1, int(round(rx1 * (hi_w - 1)))))
            y1 = max(y0 + 1, min(hi_h - 1, int(round(ry1 * (hi_h - 1)))))
            r_hi = max(0, int(round(float(st["corner_radius_px"]) * scale)))
            if st.get("filled"):
                t_hi = -1
            else:
                t_hi = max(2, int(round(float(st["stroke_width_px"]) * scale)))
            stroke_mask = _draw_rounded_rect_mask(hi_h, hi_w, x0, y0, x1, y1, r_hi, thickness=t_hi)
        else:
            pts_norm = st["points"]
            if not pts_norm:
                continue
            radius_hi = max(1, int(round(float(st["radius_px"]) * scale)))
            thickness_hi = max(2, radius_hi * 2)
            px_pts = np.array(
                [
                    [
                        max(0, min(hi_w - 1, int(round(float(p[0]) * (hi_w - 1))))),
                        max(0, min(hi_h - 1, int(round(float(p[1]) * (hi_h - 1))))),
                    ]
                    for p in pts_norm
                ],
                dtype=np.int32,
            )

            if len(px_pts) == 1 or (
                len(px_pts) == 2 and px_pts[0, 0] == px_pts[1, 0] and px_pts[0, 1] == px_pts[1, 1]
            ):
                cv2.circle(stroke_mask, (int(px_pts[0, 0]), int(px_pts[0, 1])), radius_hi, 255, thickness=-1)
            else:
                cv2.polylines(stroke_mask, [px_pts], isClosed=False, color=255, thickness=thickness_hi)
                for end_pt in (px_pts[0], px_pts[-1]):
                    cv2.circle(stroke_mask, (int(end_pt[0]), int(end_pt[1])), radius_hi, 255, thickness=-1)

        painted = stroke_mask > 0
        if target == "erase":
            result[painted] = base_label_hi[painted]
        elif target == "black":
            result[painted] = LABEL_BLACK
        elif target == "white":
            result[painted] = LABEL_WHITE
        else:
            slot_num = int(target.split("_")[1])
            if slot_num in slot_to_label:
                result[painted] = slot_to_label[slot_num]

    return result


def cleanse_image(
    image_bgr: np.ndarray,
    mode: str = "recolor",
    bw_threshold: int = DEFAULT_BW_THRESHOLD,
    color_distance_threshold: int = DEFAULT_COLOR_DISTANCE_THRESHOLD,
    denoise_strength: int = DEFAULT_DENOISE_STRENGTH,
    black_hex: str = DEFAULT_BLACK_HEX,
    white_hex: str = DEFAULT_WHITE_HEX,
    type_hex: str = DEFAULT_TYPE_HEX,
    picked_rgb: Sequence[int] | None = None,
    normalized_bgr: np.ndarray | None = None,
    type_colors: Sequence[dict[str, Any]] | None = None,
    unify_type_components: bool = True,
    edge_smooth: int = DEFAULT_EDGE_SMOOTH,
    region_overrides: Sequence[dict[str, Any]] | None = None,
    edge_trim_px: int = DEFAULT_EDGE_TRIM_PX,
    white_edge_adjust: float = 0.0,
    type1_edge_adjust: float = 0.0,
    type2_edge_adjust: float = 0.0,
    vector_smooth: bool = False,
    straight_split: bool = False,
    split_x_ratio: float | None = None,
    redraw_rounded_box: bool = False,
    render_mode: str = DEFAULT_RENDER_MODE,
    round_pen_k: float = DEFAULT_ROUND_PEN_K,
    round_pen_close: float = DEFAULT_ROUND_PEN_CLOSE,
    white_detect_mode: str = DEFAULT_WHITE_DETECT_MODE,
    white_max_saturation: int = DEFAULT_WHITE_MAX_SATURATION,
    brush_strokes: Sequence[dict[str, Any]] | None = None,
    supersample_long_edge: int = SUPERSAMPLE_LONG_EDGE,
    build_masks: bool = True,
    pre_brush_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    台形補正済み画像に対してテカリ除去・色分離・ベタ色リカラーを実行する。

    Args:
        image_bgr: 台形補正済みのBGR画像。
        mode: "original"（元色補正モード）または "recolor"（ベタ色リカラーモード）。
        bw_threshold: 白黒しきい値（0〜255、初期値128）。
        color_distance_threshold: スポイト色とのLab距離しきい値（0〜255、初期値60）。
        denoise_strength: 孤立ピクセル除去強度（0〜5、初期値1）。
        black_hex: 黒地レイヤーの再着色HEX（デフォルト #000000）。
        white_hex: 白文字レイヤーの再着色HEX（デフォルト #FFFFFF）。
        type_hex: 種別色1レイヤーの再着色HEX（後方互換用、デフォルト #E60012）。
        picked_rgb: スポイトで選択された元画像上の [R, G, B]（後方互換用）。
        normalized_bgr: 事前に計算した元色補正画像（キャッシュ利用時）。
        type_colors: 複数種別色指定 [{"picked_rgb": [r,g,b]|None, "target_hex": "#RRGGBB", "threshold": int|None}, ...]。
        unify_type_components: True の場合、2色以上の種別色で各文字・枠などの連結パーツごとに単一色へ統一して混色を防ぐ。
        edge_smooth: 輪郭なめらかさ（0〜5、初期値1）。エッジ沿いのガタつきを軽減する。
        region_overrides: 矩形区域指定の色上書き [{"x0", "y0", "x1", "y1", "target", "scope"}, ...]。
        edge_trim_px: 外周の白いゴミ除去用トリミング量（0〜10px @1000px基準）。
        white_edge_adjust: 白文字・白枠の太さ微調整（-2.0〜+2.0px）。
        type1_edge_adjust: 種別色1の太さ微調整（-2.0〜+2.0px）。
        type2_edge_adjust: 種別色2の太さ微調整（-2.0〜+2.0px）。
        vector_smooth: True の場合、vtracer(spline) で一度ベクター化して高解像度再描画する。
        straight_split: True の場合、種別色背景と黒地背景の境界を完全な垂直直線で2分割する。
        split_x_ratio: 境界X位置比率（0.05〜0.95、Noneまたは<=0で自動検出）。
        redraw_rounded_box: True の場合、種別側の白い角丸四角形を対称な幾何学図形として描き直す。

    Returns:
        出力BGR画像、元色補正BGR画像、各色2値マスク（uint8 0/255）、各色面積比率(%)等を含む辞書。
    """
    rgb_tuple = _validate_cleanse_params(
        mode=mode,
        bw_threshold=bw_threshold,
        color_distance_threshold=color_distance_threshold,
        denoise_strength=denoise_strength,
        edge_smooth=edge_smooth,
        edge_trim_px=edge_trim_px,
        white_edge_adjust=white_edge_adjust,
        type1_edge_adjust=type1_edge_adjust,
        type2_edge_adjust=type2_edge_adjust,
        picked_rgb=picked_rgb,
    )
    black_bgr = parse_hex_to_bgr(black_hex)
    white_bgr = parse_hex_to_bgr(white_hex)
    parse_hex_to_bgr(type_hex)

    # 複数種別色のリストを正規化（type_colors未指定時は従来の単色指定を1スロットとして扱う）
    raw_specs = (
        list(type_colors)
        if type_colors is not None
        else [{"picked_rgb": rgb_tuple, "target_hex": type_hex, "threshold": None}]
    )

    # 区域指定（region_overrides）のバリデーションと使用される種別色スロットの把握
    parsed_overrides: list[dict[str, Any]] = []
    override_used_slots: set[int] = set()
    for ov in (region_overrides or []):
        target = str(ov.get("target") or "type_0")
        scope = str(ov.get("scope") or "type")
        if target not in ("black", "white", "type_0", "type_1"):
            raise ValueError("区域指定の変更先(target)が不正です。")
        if scope not in ("type", "non_white", "all"):
            raise ValueError("区域指定の対象範囲(scope)が不正です。")
        x0 = max(0.0, min(1.0, float(ov.get("x0", 0.0))))
        y0 = max(0.0, min(1.0, float(ov.get("y0", 0.0))))
        x1 = max(0.0, min(1.0, float(ov.get("x1", 0.0))))
        y1 = max(0.0, min(1.0, float(ov.get("y1", 0.0))))
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        if target.startswith("type_"):
            slot_num = int(target.split("_")[1])
            if slot_num < len(raw_specs):
                override_used_slots.add(slot_num)
        parsed_overrides.append(
            {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "target": target, "scope": scope}
        )

    # 手動ブラシ／図形レタッチ／消しゴムのバリデーションと使用される種別色スロットの把握
    parsed_brushes: list[dict[str, Any]] = []
    for br in (brush_strokes or []):
        b_kind = str(br.get("kind") or "stroke")
        if b_kind not in ("stroke", "rounded_rect", "fill_rect"):
            raise ValueError("手動レタッチの操作種別(kind)が不正です。")
        b_target = str(br.get("target") or "white")
        if b_target not in ("black", "white", "type_0", "type_1", "erase"):
            raise ValueError("手動ブラシの描画色(target)が不正です。")

        if b_target.startswith("type_"):
            slot_num = int(b_target.split("_")[1])
            if slot_num < len(raw_specs):
                override_used_slots.add(slot_num)

        if b_kind in ("rounded_rect", "fill_rect"):
            raw_rect = br.get("rect")
            if not raw_rect or len(raw_rect) != 4:
                raise ValueError("図形レタッチの矩形座標(rect)が不正です。")
            rx0 = max(0.0, min(1.0, float(raw_rect[0])))
            ry0 = max(0.0, min(1.0, float(raw_rect[1])))
            rx1 = max(0.0, min(1.0, float(raw_rect[2])))
            ry1 = max(0.0, min(1.0, float(raw_rect[3])))
            if rx1 < rx0:
                rx0, rx1 = rx1, rx0
            if ry1 < ry0:
                ry0, ry1 = ry1, ry0

            if b_kind == "fill_rect":
                parsed_brushes.append(
                    {"kind": "fill_rect", "rect": [rx0, ry0, rx1, ry1], "target": b_target}
                )
            else:
                sw_px = float(br.get("stroke_width_px", 6.0))
                if not math.isfinite(sw_px) or sw_px < 0.5 or sw_px > 80.0:
                    raise ValueError("角丸枠の線の太さは 0.5〜80.0 px の範囲で指定してください。")
                cr_px = float(br.get("corner_radius_px", 18.0))
                if not math.isfinite(cr_px) or cr_px < 0.0 or cr_px > 200.0:
                    raise ValueError("角丸の半径は 0.0〜200.0 px の範囲で指定してください。")
                parsed_brushes.append(
                    {
                        "kind": "rounded_rect",
                        "rect": [rx0, ry0, rx1, ry1],
                        "stroke_width_px": sw_px,
                        "corner_radius_px": cr_px,
                        "filled": bool(br.get("filled", False)),
                        "target": b_target,
                    }
                )
        else:
            b_radius = float(br.get("radius_px", 6.0))
            if not math.isfinite(b_radius) or b_radius < 0.5 or b_radius > 80.0:
                raise ValueError("手動ブラシの太さ(radius_px)は 0.5〜80.0 px の範囲で指定してください。")
            raw_pts = br.get("points") or []
            norm_pts: list[list[float]] = []
            for p in raw_pts:
                if len(p) != 2:
                    raise ValueError("手動ブラシの座標形式が不正です。")
                px = max(0.0, min(1.0, float(p[0])))
                py = max(0.0, min(1.0, float(p[1])))
                norm_pts.append([px, py])
            if norm_pts:
                parsed_brushes.append(
                    {"kind": "stroke", "points": norm_pts, "radius_px": b_radius, "target": b_target}
                )

    active_types: list[dict[str, Any]] = []
    paint_types: list[dict[str, Any]] = []
    slot_to_label: dict[int, int] = {}
    specs_key_list: list[tuple[tuple[int, int, int] | None, int]] = []

    for slot_idx, spec in enumerate(raw_specs):
        spec_hex = str(spec.get("target_hex") or type_hex)
        spec_bgr = parse_hex_to_bgr(spec_hex)
        spec_thresh_raw = spec.get("threshold")
        spec_thresh = (
            int(spec_thresh_raw)
            if spec_thresh_raw is not None
            else int(color_distance_threshold)
        )
        if not (MIN_COLOR_DISTANCE_THRESHOLD <= spec_thresh <= MAX_COLOR_DISTANCE_THRESHOLD):
            raise ValueError(
                f"種別色{slot_idx + 1}の色距離しきい値は {MIN_COLOR_DISTANCE_THRESHOLD}〜{MAX_COLOR_DISTANCE_THRESHOLD} の範囲で指定してください。"
            )
        spec_rgb = _validate_rgb_tuple(spec.get("picked_rgb"))
        specs_key_list.append((spec_rgb, spec_thresh))
        if spec_rgb is not None or slot_idx in override_used_slots:
            label_id = LABEL_TYPE_BASE + len(paint_types)
            slot_to_label[slot_idx] = label_id
            entry = {
                "slot_index": slot_idx,
                "label_id": label_id,
                "rgb": spec_rgb,
                "hex": spec_hex,
                "bgr": spec_bgr,
                "threshold": spec_thresh,
            }
            paint_types.append(entry)
            if spec_rgb is not None:
                active_types.append(entry)

    if render_mode not in ("contour", "round_pen"):
        raise ValueError("描画モードは 'contour'（輪郭）または 'round_pen'（丸ペン整形）を指定してください。")
    if not (MIN_ROUND_PEN_K <= round_pen_k <= MAX_ROUND_PEN_K):
        raise ValueError(
            f"丸ペン整形強度 (k) は {MIN_ROUND_PEN_K}〜{MAX_ROUND_PEN_K} の範囲で指定してください。"
        )
    if not (MIN_ROUND_PEN_CLOSE <= round_pen_close <= MAX_ROUND_PEN_CLOSE):
        raise ValueError(
            f"欠け埋め強度は {MIN_ROUND_PEN_CLOSE}〜{MAX_ROUND_PEN_CLOSE} の範囲で指定してください。"
        )
    if white_detect_mode not in ("hsv", "blue_channel", "luminance"):
        raise ValueError("白抽出方式は 'hsv' / 'blue_channel' / 'luminance' のいずれかを指定してください。")
    if not (0 <= white_max_saturation <= 255):
        raise ValueError("白判定の彩度上限(S)は 0〜255 の範囲で指定してください。")

    if mode == "original":
        # 外周の白いゴミを消すため、指定pxぶん上下左右をトリミングして元のサイズへ戻す
        work_bgr = _apply_trim_edge(image_bgr, edge_trim_px)
        if normalized_bgr is not None:
            norm_bgr = _apply_trim_edge(normalized_bgr, edge_trim_px)
        else:
            norm_bgr = normalize_illumination_and_contrast(work_bgr)
        return {
            "image_bgr": norm_bgr,
            "normalized_bgr": norm_bgr,
            "mask_black": None,
            "mask_white": None,
            "mask_type": None,
            "type_masks": [],
            "layer_ratios": None,
        }

    h, w = image_bgr.shape[:2]
    target_ss_edge = max(1, int(supersample_long_edge))
    num_classes = LABEL_TYPE_BASE + len(paint_types)
    ss_slot_key = f"ss_{target_ss_edge}"
    overrides_key = tuple(
        (ov["x0"], ov["y0"], ov["x1"], ov["y1"], ov["target"], ov["scope"])
        for ov in parsed_overrides
    )
    cache_key = (
        ("src_shape", h, w),
        image_bgr.shape,
        int(bw_threshold),
        int(color_distance_threshold),
        int(denoise_strength),
        int(edge_smooth),
        tuple(rgb_tuple) if rgb_tuple else None,
        tuple(specs_key_list),
        bool(unify_type_components),
        overrides_key,
        int(edge_trim_px),
        float(white_edge_adjust),
        float(type1_edge_adjust),
        float(type2_edge_adjust),
        bool(vector_smooth),
        bool(straight_split),
        float(split_x_ratio) if split_x_ratio is not None else None,
        bool(redraw_rounded_box),
        str(render_mode),
        float(round_pen_k),
        float(round_pen_close),
        str(white_detect_mode),
        int(white_max_saturation),
        target_ss_edge,
        tuple(sorted(override_used_slots)),
    )
    cached_entry = (
        pre_brush_cache.get(ss_slot_key)
        if isinstance(pre_brush_cache, dict)
        else None
    )

    if isinstance(cached_entry, dict) and cached_entry.get("key") == cache_key:
        label_hi = cached_entry["base_label_hi"]
        slot_to_label = dict(cached_entry["slot_to_label"])
        detected_split_x_ratio = cached_entry["detected_split_x_ratio"]
        norm_bgr = cached_entry["norm_bgr"]
        hi_h, hi_w = label_hi.shape[:2]
    else:
        # 外周の白いゴミを消すため、指定pxぶん上下左右をトリミングして元のサイズへ戻す
        work_bgr = _apply_trim_edge(image_bgr, edge_trim_px)
        if normalized_bgr is not None:
            norm_bgr = _apply_trim_edge(normalized_bgr, edge_trim_px)
        else:
            norm_bgr = normalize_illumination_and_contrast(work_bgr)

        src_long = max(h, w)
        # 1. スーパーサンプリング（高解像度化）: 長辺 target_ss_edge 相当へ Lanczos4 補間でアップスケールしてから色分離を行う
        if src_long < target_ss_edge:
            ss = float(target_ss_edge) / float(src_long)
            hi_w = max(1, int(round(w * ss)))
            hi_h = max(1, int(round(h * ss)))
            hi_bgr = cv2.resize(work_bgr, (hi_w, hi_h), interpolation=cv2.INTER_LANCZOS4)
            hi_norm_bgr = cv2.resize(norm_bgr, (hi_w, hi_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            ss = 1.0
            hi_w, hi_h = w, h
            hi_bgr = work_bgr
            hi_norm_bgr = norm_bgr
        hi_long_edge = max(hi_w, hi_h)

        # 白領域の抽出: 色空間（HSV明度V+無彩色S または RGB青チャンネルB）でオレンジ等の白飛びを防ぐ
        hi_lab = cv2.cvtColor(hi_bgr, cv2.COLOR_BGR2LAB)
        hi_chroma = np.hypot(hi_lab[:, :, 1].astype(np.float32) - 128.0, hi_lab[:, :, 2].astype(np.float32) - 128.0)

        hi_hsv = None
        if white_detect_mode == "hsv":
            hi_hsv = cv2.cvtColor(hi_bgr, cv2.COLOR_BGR2HSV)
            primary_ch = hi_hsv[:, :, 2]
            sat_ch = hi_hsv[:, :, 1].astype(np.float32)
        elif white_detect_mode == "blue_channel":
            # 赤・オレンジ系はRGBのB(青)成分が極端に低いため、白地・白文字とくっきり分離できる
            primary_ch = hi_bgr[:, :, 0]
            sat_ch = None
        else:
            primary_ch = hi_lab[:, :, 0]
            sat_ch = None

        l_clean_u8 = _estimate_glare_removed_l(primary_ch, chroma=hi_chroma)
        del hi_lab, hi_chroma, primary_ch
        if hi_hsv is not None:
            del hi_hsv

        # バイラテラルフィルタで文字やピリオド等のエッジ・隙間を保ったまま細かなガタつきだけ穏やかに平滑化する
        if edge_smooth > 0:
            bf_sigma_color = 15.0 + 5.0 * float(edge_smooth)
            bf_sigma_space = (3.0 + float(edge_smooth)) * ss * 0.6
            l_clean = cv2.bilateralFilter(
                l_clean_u8, d=5, sigmaColor=bf_sigma_color, sigmaSpace=bf_sigma_space
            ).astype(np.float32)
        else:
            l_clean = l_clean_u8.astype(np.float32)
        del l_clean_u8

        # 軽いガウシアンぼかしを掛けてから2値化し、ピクセル段差の波打ちを抑える
        blur_sig = max(0.7, 0.7 * ss)
        l_hi = cv2.GaussianBlur(l_clean, (0, 0), sigmaX=blur_sig, sigmaY=blur_sig)
        del l_clean
        if white_detect_mode == "hsv" and sat_ch is not None:
            s_hi = cv2.GaussianBlur(sat_ch, (0, 0), sigmaX=blur_sig, sigmaY=blur_sig)
            # 明るさ(V)がしきい値以上、かつ彩度(S)が上限以下（＝無彩色）のみを白と判定する
            white_hi = (l_hi >= float(bw_threshold)) & (s_hi <= float(white_max_saturation))
            del s_hi
        else:
            white_hi = l_hi >= float(bw_threshold)
        del l_hi, sat_ch, hi_bgr, work_bgr
        label_hi = np.where(white_hi, LABEL_WHITE, LABEL_BLACK).astype(np.uint8)

        # 有効な種別色が1つ以上指定されていれば、高解像度上でLab空間の色距離を計算し最近傍を割り当てる
        if active_types:
            norm_lab_hi = cv2.cvtColor(hi_norm_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            chroma_hi = np.hypot(norm_lab_hi[:, :, 1] - 128.0, norm_lab_hi[:, :, 2] - 128.0)

            num_types = len(active_types)
            dist_stack = np.empty((num_types, hi_h, hi_w), dtype=np.float32)
            valid_stack = np.zeros((num_types, hi_h, hi_w), dtype=bool)
            chromatic_mask = np.zeros(num_types, dtype=bool)

            for idx, tspec in enumerate(active_types):
                r, g, b = tspec["rgb"]
                picked_bgr_pixel = np.array([[[b, g, r]]], dtype=np.uint8)
                picked_lab_pixel = cv2.cvtColor(picked_bgr_pixel, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]

                picked_chroma = float(np.hypot(picked_lab_pixel[1] - 128.0, picked_lab_pixel[2] - 128.0))
                d_l = norm_lab_hi[:, :, 0] - picked_lab_pixel[0]
                d_a = norm_lab_hi[:, :, 1] - picked_lab_pixel[1]
                d_b = norm_lab_hi[:, :, 2] - picked_lab_pixel[2]

                if picked_chroma >= 10.0:
                    chromatic_mask[idx] = True
                    # 有彩色の種別色では、光沢による明度差(L)の重みを下げて色味(a*, b*)を重視する
                    # 2色膜（例: 橙とえんじ赤）でも見分けやすいよう、明度差も少し(0.45)残して分離能を確保する
                    # 彩度下限を0.55倍に保つことで密集文字（「特急」等）の白隙間に色が滲んで潰れるのを防ぐ
                    l_weight = 0.45 if num_types > 1 else 0.20
                    weighted_dist = np.sqrt((l_weight * d_l) ** 2 + (2.0 * d_a) ** 2 + (2.0 * d_b) ** 2)
                    min_chroma = max(16.0, picked_chroma * 0.55)
                else:
                    weighted_dist = np.sqrt(d_l ** 2 + d_a ** 2 + d_b ** 2)
                    min_chroma = 0.0

                dist_stack[idx] = weighted_dist
                valid_stack[idx] = (weighted_dist <= float(tspec["threshold"])) & (chroma_hi >= min_chroma)

            del norm_lab_hi

            # 有効と判定された種別色候補の中で距離が最小のものを選択する
            masked_dist = np.where(valid_stack, dist_stack, np.inf)
            best_type_idx = np.argmin(masked_dist, axis=0)
            any_type_valid = np.any(valid_stack, axis=0)
            active_label_ids = np.array([tspec["label_id"] for tspec in active_types], dtype=np.uint8)
            label_hi[any_type_valid] = active_label_ids[best_type_idx[any_type_valid]]
            del masked_dist, best_type_idx, valid_stack

            nearest_idx_all: np.ndarray | None = None

            # 種別色背景と白文字の境界に生じる薄い中間色の「黒フチ」を、最も近い有彩種別色へ吸収する
            if np.any(chromatic_mask) and np.any(any_type_valid) and np.any(white_hi):
                dilate_k = max(5, int(round(4.0 * ss)) | 1)
                dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
                near_type_hi = cv2.dilate(any_type_valid.astype(np.uint8), dilate_kernel) > 0
                near_white_hi = cv2.dilate(white_hi.astype(np.uint8), dilate_kernel) > 0

                # 白黒ではなく、かつ種別色にも白にも隣接する境界領域
                max_halo_thresh = max(float(tspec["threshold"]) for tspec in active_types) * 1.6
                nearest_idx_all = (
                    np.argmin(dist_stack, axis=0)
                    if num_types > 1
                    else np.zeros((hi_h, hi_w), dtype=np.intp)
                )
                nearest_dist_all = np.min(dist_stack, axis=0)
                border_halo = (
                    (~white_hi)
                    & (~any_type_valid)
                    & near_type_hi
                    & near_white_hi
                    & ((chroma_hi >= 4.0) | (nearest_dist_all <= max_halo_thresh))
                )
                label_hi[border_halo] = active_label_ids[nearest_idx_all[border_halo]]
                del near_type_hi, near_white_hi, nearest_dist_all, border_halo

            del any_type_valid, chroma_hi

            # 種別色枠内の白文字や枠線周囲に生じる独立した黒フチ・黒斑点を連結成分解析で除去する
            any_type_mask_u8 = (label_hi >= LABEL_TYPE_BASE).astype(np.uint8)
            if np.any(chromatic_mask) and np.any(any_type_mask_u8):
                short_hi = min(hi_h, hi_w)
                zone_k = max(21, min(121, int(round(short_hi * 0.15))))
                if zone_k % 2 == 0:
                    zone_k += 1
                if max(hi_h, hi_w) > 800:
                    z_scale = 600.0 / float(max(hi_h, hi_w))
                    zw = max(1, int(round(hi_w * z_scale)))
                    zh = max(1, int(round(hi_h * z_scale)))
                    small_type_mask = cv2.resize(
                        any_type_mask_u8, (zw, zh), interpolation=cv2.INTER_NEAREST
                    )
                    small_zk = max(3, int(round(zone_k * z_scale)))
                    if small_zk % 2 == 0:
                        small_zk += 1
                    zone_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (small_zk, small_zk))
                    closed_small = cv2.morphologyEx(small_type_mask, cv2.MORPH_CLOSE, zone_kernel)
                    closed_type = cv2.resize(
                        closed_small, (hi_w, hi_h), interpolation=cv2.INTER_NEAREST
                    )
                    del small_type_mask, closed_small
                else:
                    zone_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (zone_k, zone_k))
                    closed_type = cv2.morphologyEx(any_type_mask_u8, cv2.MORPH_CLOSE, zone_kernel)

                # 外輪郭の内側をすべて塗りつぶし、「急」や「D」「O」等の白文字で閉じた穴も種別色ゾーンに含める
                filled_type = np.zeros_like(any_type_mask_u8)
                contours, _ = cv2.findContours(any_type_mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cv2.drawContours(filled_type, contours, -1, 1, thickness=cv2.FILLED)
                type_zone = (filled_type > 0) | (closed_type > 0)
                del filled_type, closed_type

                black_mask_u8 = (label_hi == LABEL_BLACK).astype(np.uint8)
                num_labels, comp_labels, comp_stats, _ = cv2.connectedComponentsWithStats(
                    black_mask_u8, connectivity=8
                )
                del black_mask_u8
                if num_labels > 1:
                    total_hi_px = float(label_hi.size)
                    max_fringe_area = total_hi_px * 0.03
                    type_adjacent = cv2.dilate(
                        any_type_mask_u8, np.ones((3, 3), dtype=np.uint8)
                    ) > 0
                    if nearest_idx_all is None:
                        nearest_idx_all = (
                            np.argmin(dist_stack, axis=0)
                            if num_types > 1
                            else np.zeros((hi_h, hi_w), dtype=np.intp)
                        )

                    for comp_id in range(1, num_labels):
                        area = float(comp_stats[comp_id, cv2.CC_STAT_AREA])
                        if area <= 0.0 or area >= max_fringe_area:
                            continue
                        x0 = int(comp_stats[comp_id, cv2.CC_STAT_LEFT])
                        y0 = int(comp_stats[comp_id, cv2.CC_STAT_TOP])
                        cw_box = int(comp_stats[comp_id, cv2.CC_STAT_WIDTH])
                        ch_box = int(comp_stats[comp_id, cv2.CC_STAT_HEIGHT])
                        sub_comp = comp_labels[y0 : y0 + ch_box, x0 : x0 + cw_box] == comp_id

                        touches_type = np.any(type_adjacent[y0 : y0 + ch_box, x0 : x0 + cw_box] & sub_comp)
                        in_zone_ratio = (
                            float(np.count_nonzero(type_zone[y0 : y0 + ch_box, x0 : x0 + cw_box] & sub_comp))
                            / area
                        )
                        if touches_type or in_zone_ratio >= 0.80:
                            # 成分内の各画素から最も近い種別色ラベルへ置換（2色幕でも自然な境界色で補完）
                            sub_nearest = nearest_idx_all[y0 : y0 + ch_box, x0 : x0 + cw_box]
                            sub_labels = label_hi[y0 : y0 + ch_box, x0 : x0 + cw_box]
                            sub_labels[sub_comp] = active_label_ids[sub_nearest[sub_comp]]
                    del type_adjacent
                del comp_labels, type_zone
            del any_type_mask_u8

            # 2色種別幕で「文字のフチに別な種別色が混ざる」現象を防ぐため、独立した連結パーツごとに単一色へ統一する
            if unify_type_components and len(active_types) > 1:
                unified_type_u8 = (label_hi >= LABEL_TYPE_BASE).astype(np.uint8)
                n_tcomp, t_comp_labels, t_comp_stats, _ = cv2.connectedComponentsWithStats(
                    unified_type_u8, connectivity=8
                )
                del unified_type_u8
                if n_tcomp > 1:
                    sorted_dists = np.sort(dist_stack, axis=0)
                    margin_map = sorted_dists[1] - sorted_dists[0]
                    del sorted_dists
                    if nearest_idx_all is None:
                        nearest_idx_all = np.argmin(dist_stack, axis=0)
                    best_idx_map = nearest_idx_all
                    for comp_id in range(1, n_tcomp):
                        x0 = int(t_comp_stats[comp_id, cv2.CC_STAT_LEFT])
                        y0 = int(t_comp_stats[comp_id, cv2.CC_STAT_TOP])
                        cw_box = int(t_comp_stats[comp_id, cv2.CC_STAT_WIDTH])
                        ch_box = int(t_comp_stats[comp_id, cv2.CC_STAT_HEIGHT])
                        sub_mask = t_comp_labels[y0 : y0 + ch_box, x0 : x0 + cw_box] == comp_id
                        sub_best = best_idx_map[y0 : y0 + ch_box, x0 : x0 + cw_box][sub_mask]
                        sub_margin = margin_map[y0 : y0 + ch_box, x0 : x0 + cw_box][sub_mask]
                        # 距離差（確信度マージン）が最大な文字中心部の投票でパーツ全体の種別色を決定する
                        votes = np.bincount(
                            sub_best,
                            weights=np.maximum(sub_margin, 0.1),
                            minlength=len(active_types),
                        )
                        chosen_idx = int(np.argmax(votes))
                        sub_labels = label_hi[y0 : y0 + ch_box, x0 : x0 + cw_box]
                        sub_labels[sub_mask] = int(active_label_ids[chosen_idx])
                    del margin_map
                del t_comp_labels

            del dist_stack, nearest_idx_all

        del white_hi, hi_norm_bgr

        # ユーザーによる矩形区域指定（EやPだけ種別色を変える等）を上書き適用
        if parsed_overrides:
            for ov in parsed_overrides:
                px0 = max(0, min(hi_w - 1, int(round(ov["x0"] * hi_w))))
                py0 = max(0, min(hi_h - 1, int(round(ov["y0"] * hi_h))))
                px1 = max(px0 + 1, min(hi_w, int(round(ov["x1"] * hi_w))))
                py1 = max(py0 + 1, min(hi_h, int(round(ov["y1"] * hi_h))))

                target = ov["target"]
                if target == "black":
                    target_label = LABEL_BLACK
                elif target == "white":
                    target_label = LABEL_WHITE
                else:
                    slot_num = int(target.split("_")[1])
                    if slot_num not in slot_to_label:
                        continue
                    target_label = slot_to_label[slot_num]

                sub_roi = label_hi[py0:py1, px0:px1]
                scope = ov["scope"]
                if scope == "type":
                    mask_roi = sub_roi >= LABEL_TYPE_BASE
                elif scope == "non_white":
                    mask_roi = sub_roi != LABEL_WHITE
                else:
                    mask_roi = np.ones_like(sub_roi, dtype=bool)
                sub_roi[mask_roi] = target_label

        # 幾何学クリーンアップ（背景2分割の垂直直線化 ＆ 白い角丸四角形の対称再描画）
        detected_split_x_ratio: float | None = None
        if straight_split or redraw_rounded_box:
            label_hi, detected_split_x_ratio = _apply_geometric_cleanup(
                label_hi=label_hi,
                paint_types=paint_types,
                straight_split=straight_split,
                split_x_ratio=split_x_ratio,
                redraw_rounded_box=redraw_rounded_box,
            )

        # 3. 距離変換を使ったサブピクセル単位の太さ微調整（-2.0px 〜 +2.0px）
        class_adjust_px: dict[int, float] = {LABEL_WHITE: float(white_edge_adjust)}
        if 0 in slot_to_label:
            class_adjust_px[slot_to_label[0]] = float(type1_edge_adjust)
        if 1 in slot_to_label:
            class_adjust_px[slot_to_label[1]] = float(type2_edge_adjust)
        label_hi = _apply_sdf_edge_adjust(label_hi, num_classes, class_adjust_px, hi_long_edge)

        # 線幅ベース・丸ペン整形（円形モルフォロジー）モード:
        # 文字連結成分ごとに線半径 R を推定し、MORPH_OPEN → MORPH_CLOSE で輪郭を滑らかに整える
        if render_mode == "round_pen":
            from core.round_pen import apply_round_pen_shaping

            label_hi = apply_round_pen_shaping(
                label_hi=label_hi,
                paint_types=[True] * len(paint_types),
                k=float(round_pen_k),
                close_ratio=float(round_pen_close),
            )

        # 2. ベクター曲線による輪郭クリーンアップ（任意ON/OFF）
        if vector_smooth:
            from core.export_svg import vector_smooth_label_map

            label_hi = vector_smooth_label_map(label_hi, num_classes)

        # 1. 高解像度マスクに対する軽いガウシアンぼかし → argmax 再二値化（丸ゴシック向けの滑らかな曲線化）
        if denoise_strength > 0 or edge_smooth > 0:
            base_sigma = 0.30 * float(denoise_strength) + 0.22 * float(edge_smooth)
            contour_sigma = max(0.35, base_sigma) * float(ss) * 0.65
            scores = np.empty((num_classes, hi_h, hi_w), dtype=np.float32)
            for cls_id in range(num_classes):
                one_hot = (label_hi == cls_id).astype(np.float32)
                scores[cls_id] = cv2.GaussianBlur(
                    one_hot, (0, 0), sigmaX=contour_sigma, sigmaY=contour_sigma
                )
            label_hi = np.argmax(scores, axis=0).astype(np.uint8)
            del scores

        if isinstance(pre_brush_cache, dict):
            pre_brush_cache[ss_slot_key] = {
                "key": cache_key,
                "base_label_hi": label_hi.copy(),
                "slot_to_label": dict(slot_to_label),
                "detected_split_x_ratio": detected_split_x_ratio,
                "norm_bgr": norm_bgr,
            }

    # Phase 5: 手動ブラシ／消しゴムによる最終レタッチを適用（自動整形の後に行い、手描き修正を維持する）
    if parsed_brushes:
        label_hi = _apply_brush_strokes(label_hi, parsed_brushes, slot_to_label)

    # 高解像度(3000px相当)上で指定HEX色を塗り分け、INTER_AREA で出力解像度へ縮小して自然なアンチエイリアスを得る
    recolored_hi = np.empty((hi_h, hi_w, 3), dtype=np.uint8)
    recolored_hi[label_hi == LABEL_BLACK] = black_bgr
    recolored_hi[label_hi == LABEL_WHITE] = white_bgr
    for tspec in paint_types:
        recolored_hi[label_hi == tspec["label_id"]] = tspec["bgr"]

    if hi_w != w or hi_h != h:
        recolored_bgr = cv2.resize(recolored_hi, (w, h), interpolation=cv2.INTER_AREA)
        del recolored_hi
    else:
        recolored_bgr = recolored_hi

    if not build_masks:
        counts = np.bincount(label_hi.ravel(), minlength=num_classes)
        total_hi = float(label_hi.size) if label_hi.size > 0 else 1.0
        type_ratio_list = [
            round(float(counts[tspec["label_id"]]) / total_hi * 100.0, 2)
            for tspec in paint_types
        ]
        type_total = sum(int(counts[tspec["label_id"]]) for tspec in paint_types)
        layer_ratios = {
            "black": round(float(counts[LABEL_BLACK]) / total_hi * 100.0, 2),
            "white": round(float(counts[LABEL_WHITE]) / total_hi * 100.0, 2),
            "type": round(float(type_total) / total_hi * 100.0, 2),
            "types": type_ratio_list,
        }
        return {
            "image_bgr": recolored_bgr,
            "normalized_bgr": norm_bgr,
            "mask_black": None,
            "mask_white": None,
            "mask_type": None,
            "type_masks": [],
            "layer_ratios": layer_ratios,
            "detected_split_x_ratio": detected_split_x_ratio,
        }

    if hi_w != w or hi_h != h:
        # Phase 3 (SVG変換) 用の1倍解像度2値マスクも面積平均ベースの argmax で排他的に生成
        down_scores = np.empty((num_classes, h, w), dtype=np.float32)
        for cls_id in range(num_classes):
            down_scores[cls_id] = cv2.resize(
                (label_hi == cls_id).astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_AREA,
            )
        label_map = np.argmax(down_scores, axis=0).astype(np.uint8)
        del down_scores
    else:
        label_map = label_hi

    # Phase 3のSVG変換にも使えるよう、各色の排他的な2値マスク（0 or 255）を生成
    mask_black = np.where(label_map == LABEL_BLACK, 255, 0).astype(np.uint8)
    mask_white = np.where(label_map == LABEL_WHITE, 255, 0).astype(np.uint8)

    type_masks: list[dict[str, Any]] = []
    mask_type = np.zeros((h, w), dtype=np.uint8)
    type_ratio_list: list[float] = []
    total_pixels = float(label_map.size) if label_map.size > 0 else 1.0

    for tspec in paint_types:
        t_mask = np.where(label_map == tspec["label_id"], 255, 0).astype(np.uint8)
        mask_type = np.maximum(mask_type, t_mask)
        t_ratio = round(float(np.count_nonzero(t_mask)) / total_pixels * 100.0, 2)
        type_ratio_list.append(t_ratio)
        type_masks.append(
            {
                "slot_index": tspec["slot_index"],
                "hex": tspec["hex"],
                "mask": t_mask,
            }
        )

    layer_ratios = {
        "black": round(float(np.count_nonzero(mask_black)) / total_pixels * 100.0, 2),
        "white": round(float(np.count_nonzero(mask_white)) / total_pixels * 100.0, 2),
        "type": round(float(np.count_nonzero(mask_type)) / total_pixels * 100.0, 2),
        "types": type_ratio_list,
    }

    return {
        "image_bgr": recolored_bgr,
        "normalized_bgr": norm_bgr,
        "mask_black": mask_black,
        "mask_white": mask_white,
        "mask_type": mask_type,
        "type_masks": type_masks,
        "layer_ratios": layer_ratios,
        "detected_split_x_ratio": detected_split_x_ratio,
    }
