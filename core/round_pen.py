"""
方向幕クレンジング - 線幅ベース・丸ペン整形（円形モルフォロジー）モジュール

高解像度マスク（長辺 3000px 相当）上の各文字連結成分に対して、
距離変換と細線化（スケルトン）から文字ごとの標準線半径 R を自動推定し、
真円カーネル（cv2.MORPH_ELLIPSE）による MORPH_OPEN → MORPH_CLOSE を適用して
字形を保ったまま輪郭のガタつき・トゲ・欠けを滑らかに整形する。
"""

from __future__ import annotations

import cv2
import numpy as np

from core.skeleton import zhang_suen_thinning

# ラベル定数（core/cleansing.py と一致させる）
LABEL_BLACK: int = 0
LABEL_WHITE: int = 1
LABEL_TYPE_BASE: int = 2

# 丸ペン整形パラメータのデフォルト値と許容範囲
DEFAULT_ROUND_PEN_K: float = 0.60
MIN_ROUND_PEN_K: float = 0.30
MAX_ROUND_PEN_K: float = 0.95

DEFAULT_ROUND_PEN_CLOSE: float = 0.00
MIN_ROUND_PEN_CLOSE: float = 0.00
MAX_ROUND_PEN_CLOSE: float = 0.60


def _build_ellipse_kernel(radius_px: float) -> np.ndarray | None:
    """
    指定半径（ピクセル）に対応する奇数サイズの真円カーネルを生成する。
    半径が 0.75px 未満の場合は整形不要として None を返す。
    """
    if radius_px < 0.75:
        return None
    # 直径 = 2 * radius + 1 を最寄りの奇数（最小 3）に丸める
    k_size = int(round(radius_px * 2.0)) + 1
    if k_size % 2 == 0:
        k_size += 1
    k_size = max(3, k_size)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))


def _estimate_component_stroke_radius(
    comp_roi: np.ndarray,
    dist: np.ndarray | None = None,
) -> float:
    """
    単一文字 ROI（uint8, 0/255）から標準的な線半径 R（ピクセル）を推定する。

    距離変換（DIST_L2）で各画素から輪郭までの最短距離を求め、
    細線化（Zhang-Suen）で抽出した中心線上の距離値の 45 パーセンタイルを代表半径 R とする。
    """
    if comp_roi.size == 0 or not np.any(comp_roi > 0):
        return 0.0

    # 高解像度マスク上で正確なユークリッド距離を計算する（呼び出し元で計算済みなら再利用）
    if dist is None:
        dist = cv2.distanceTransform(comp_roi, cv2.DIST_L2, 5)
    max_dist = float(dist.max())
    if max_dist <= 0.0:
        return 0.0

    h, w = comp_roi.shape[:2]
    max_dim = max(h, w)

    # 細線化の計算負荷を抑えるため、大きい ROI は縮小してからスケルトン抽出する
    if max_dim > 256:
        scale = 256.0 / float(max_dim)
        sw = max(3, int(round(w * scale)))
        sh = max(3, int(round(h * scale)))
        small_mask = cv2.resize(comp_roi, (sw, sh), interpolation=cv2.INTER_NEAREST)
        skel_small = zhang_suen_thinning(small_mask, max_iters=60)
        sy, sx = np.where(skel_small > 0)
        if len(sy) > 0:
            # 縮小座標を元 ROI の距離マップへ逆写像して実寸半径を取得する
            oy = np.clip(np.round(sy / scale).astype(np.int32), 0, h - 1)
            ox = np.clip(np.round(sx / scale).astype(np.int32), 0, w - 1)
            skel_vals = dist[oy, ox]
        else:
            skel_vals = np.empty((0,), dtype=np.float32)
    else:
        skel = zhang_suen_thinning(comp_roi, max_iters=60)
        skel_vals = dist[skel > 0]

    # 交差部での過大評価を避けるため、中心線上の 45 パーセンタイルを採用する
    valid_vals = skel_vals[skel_vals > 0.5]
    if len(valid_vals) >= 3:
        return float(np.percentile(valid_vals, 45))

    # ピリオド・濁点などの極小パーツは最大距離の 85% を半径とみなす
    return max_dist * 0.85


def _infer_surrounding_label(
    label_roi: np.ndarray,
    comp_mask_roi: np.ndarray,
    comp_label: int,
    ring_kernel: np.ndarray | None = None,
) -> int:
    """
    文字連結成分の外周 2px リングを参照し、周囲の背景ラベルを推定する。
    """
    if ring_kernel is None:
        ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(comp_mask_roi, ring_kernel, iterations=1)
    ring_mask = (dilated > 0) & (comp_mask_roi == 0)

    ring_labels = label_roi[ring_mask]
    # 同じ文字色ラベル以外の画素を優先して最頻ラベルを取得する
    other_labels = ring_labels[ring_labels != comp_label]
    if other_labels.size > 0:
        counts = np.bincount(other_labels.astype(np.int32))
        return int(np.argmax(counts))

    return LABEL_BLACK


def apply_round_pen_shaping(
    label_hi: np.ndarray,
    paint_types: list[bool],
    k: float = DEFAULT_ROUND_PEN_K,
    close_ratio: float = DEFAULT_ROUND_PEN_CLOSE,
) -> np.ndarray:
    """
    高解像度ラベルマップの各文字連結成分に対し、線幅ベースの円形モルフォロジー整形を適用する。

    1. 白ラベルおよび有効な種別色ラベルごとに連結成分を抽出する。
    2. 背景ベタ面（大面積・極太半径・外周接領域）を除外し、文字成分のみを対象にする。
    3. 文字ごとに線半径 R を推定し、R * k の真円カーネルで MORPH_OPEN（ガタつき・トゲ除去）、
       続けて R * close_ratio の真円カーネルで MORPH_CLOSE（欠け・くびれ埋め）を行う。
    4. 削られた画素は周囲背景ラベルへ戻し、丸ペンで整えた滑らかなラベルマップを返す。
    """
    if not (MIN_ROUND_PEN_K <= k <= MAX_ROUND_PEN_K):
        raise ValueError(
            f"丸ペン整形強度 (k) は {MIN_ROUND_PEN_K}〜{MAX_ROUND_PEN_K} の範囲で指定してください。"
        )
    if not (MIN_ROUND_PEN_CLOSE <= close_ratio <= MAX_ROUND_PEN_CLOSE):
        raise ValueError(
            f"欠け埋め強度は {MIN_ROUND_PEN_CLOSE}〜{MAX_ROUND_PEN_CLOSE} の範囲で指定してください。"
        )

    hi_h, hi_w = label_hi.shape[:2]
    total_area = float(hi_h * hi_w)
    max_bg_radius = max(14.0, float(hi_h) * 0.055)

    out_labels = label_hi.copy()
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # 白文字（および白枠内文字）と有効な種別色のラベルを処理対象にする
    target_labels: list[int] = [LABEL_WHITE]
    for slot_idx, enabled in enumerate(paint_types):
        if enabled:
            target_labels.append(LABEL_TYPE_BASE + slot_idx)

    for lbl in target_labels:
        lbl_mask = (label_hi == lbl).astype(np.uint8) * 255
        if not np.any(lbl_mask):
            continue

        num_labels, cc_map, stats, _ = cv2.connectedComponentsWithStats(
            lbl_mask, connectivity=8
        )

        for cc_id in range(1, num_labels):
            x = int(stats[cc_id, cv2.CC_STAT_LEFT])
            y = int(stats[cc_id, cv2.CC_STAT_TOP])
            w = int(stats[cc_id, cv2.CC_STAT_WIDTH])
            h = int(stats[cc_id, cv2.CC_STAT_HEIGHT])
            area = float(stats[cc_id, cv2.CC_STAT_AREA])

            # ごく小さい点ゴミ・背景ベタ面は文字整形から除外する
            if area < 12.0:
                continue
            if area > total_area * 0.08:
                continue

            touches_border = (x == 0 or y == 0 or (x + w) >= hi_w or (y + h) >= hi_h)
            if touches_border and area > total_area * 0.015:
                continue

            # パディング付き ROI を切り出して半径推定とモルフォロジーを局所実行する
            base_pad = 8
            x0 = max(0, x - base_pad)
            y0 = max(0, y - base_pad)
            x1 = min(hi_w, x + w + base_pad)
            y1 = min(hi_h, y + h + base_pad)

            comp_roi_orig = ((cc_map[y0:y1, x0:x1] == cc_id).astype(np.uint8)) * 255

            # 距離変換の最大値でも背景ベタ面（角丸枠や背景帯）を弾く
            dist_check = cv2.distanceTransform(comp_roi_orig, cv2.DIST_L2, 5)
            max_radius = float(dist_check.max())
            if max_radius > max_bg_radius or max_radius < 1.2:
                continue

            stroke_r = _estimate_component_stroke_radius(comp_roi_orig, dist=dist_check)
            if stroke_r < 1.0:
                continue

            open_kernel = _build_ellipse_kernel(stroke_r * k)
            close_kernel = _build_ellipse_kernel(stroke_r * close_ratio)
            if open_kernel is None and close_kernel is None:
                continue

            # 外周でクリップされないよう追加余白を付けてモルフォロジーを実行する
            morph_pad = max(
                open_kernel.shape[0] if open_kernel is not None else 0,
                close_kernel.shape[0] if close_kernel is not None else 0,
            ) + 2

            padded = cv2.copyMakeBorder(
                comp_roi_orig,
                morph_pad,
                morph_pad,
                morph_pad,
                morph_pad,
                cv2.BORDER_CONSTANT,
                value=0,
            )

            shaped_padded = padded
            if open_kernel is not None:
                shaped_padded = cv2.morphologyEx(
                    shaped_padded, cv2.MORPH_OPEN, open_kernel
                )
            if close_kernel is not None:
                shaped_padded = cv2.morphologyEx(
                    shaped_padded, cv2.MORPH_CLOSE, close_kernel
                )

            shaped_roi = shaped_padded[
                morph_pad : morph_pad + comp_roi_orig.shape[0],
                morph_pad : morph_pad + comp_roi_orig.shape[1],
            ]

            # MORPH_OPEN で全消滅してしまった極細パーツは元の形状を維持する
            if not np.any(shaped_roi > 0):
                continue

            label_roi_before = label_hi[y0:y1, x0:x1]
            bg_label = _infer_surrounding_label(
                label_roi_before, comp_roi_orig, lbl, ring_kernel=ring_kernel
            )

            out_roi = out_labels[y0:y1, x0:x1]
            orig_bool = comp_roi_orig > 0
            shaped_bool = shaped_roi > 0

            # 削られた輪郭突起を周囲背景ラベルに戻す
            removed_mask = orig_bool & (~shaped_bool)
            out_roi[removed_mask] = bg_label

            # CLOSE で補完された箇所は元の文字領域または周囲背景上のみに書き込む
            added_or_kept = shaped_bool & (orig_bool | (out_roi == bg_label))
            out_roi[added_or_kept] = lbl

    return out_labels
