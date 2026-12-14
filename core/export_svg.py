# -*- coding: utf-8 -*-
"""
色別レイヤー・ミラーリング・白文字抜き出し対応インレタSVG生成モジュール（Phase 3）。

クレンジング済みの色別2値マスク（黒地・種別色1/2・白文字）をそれぞれ
vtracer (binary モード / Config.bw()) でベクター化し、正確な実寸(mm)を持つ
<g id="layer_..."> グループ分けされた単一SVGを生成する。
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import vtracer

from core.cleansing import parse_hex_to_bgr

# ベクタートレース品質と変換速度を両立するための入力マスク長辺範囲（px）
MIN_TRACE_LONG_EDGE: int = 1000
MAX_TRACE_LONG_EDGE: int = 2400

_PATH_TOKEN_RE = re.compile(r"[MmLlHhVvCcZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def _prepare_trace_mask(mask_u8: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """
    2値マスクをトレース用解像度へリサイズする。
    形状のエッジがぼやけないよう INTER_NEAREST を使用する。
    """
    h, w = mask_u8.shape[:2]
    if w == target_w and h == target_h:
        return mask_u8
    return cv2.resize(mask_u8, (target_w, target_h), interpolation=cv2.INTER_NEAREST)


def _trace_binary_mask_to_paths(
    mask_u8: np.ndarray,
    corner_threshold: int = 60,
    length_threshold: float = 4.0,
    splice_threshold: int = 45,
) -> list[str]:
    """
    2値マスク（対象色=255, それ以外=0）を vtracer の binary モードでベクター化し、
    SVG <path> の d 属性文字列リストを返す。
    """
    if mask_u8 is None or mask_u8.size == 0 or not np.any(mask_u8):
        return []

    h, w = mask_u8.shape[:2]
    # vtracer.Config.bw() の仕様に合わせて「対象色=黒(0,0,0,255)、背景=白(255,255,255,255)」のRGBA画像を作成
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    fg = mask_u8 > 0
    rgba[fg, 0] = 0
    rgba[fg, 1] = 0
    rgba[fg, 2] = 0

    cfg = vtracer.Config.bw()
    # 滑らかなベジェ曲線を生成するためのスプライン設定
    cfg.mode = "spline"
    cfg.filter_speckle = 4
    cfg.corner_threshold = corner_threshold
    cfg.length_threshold = length_threshold
    cfg.splice_threshold = splice_threshold
    cfg.path_precision = 3

    svg_raw = cfg.convert_pixels(rgba.tobytes(), w, h)
    root = ET.fromstring(svg_raw)

    paths: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("path"):
            d_attr = elem.attrib.get("d", "").strip()
            if d_attr:
                paths.append(d_attr)
    return paths


def _parse_svg_path_subpaths(
    d_attr: str,
    scale_x: float,
    scale_y: float,
    bezier_steps: int = 8,
) -> list[np.ndarray]:
    """
    SVGの <path d="..."> 文字列をポリゴン頂点配列のリスト（1要素=1サブパス）へ変換する。
    vtracerが出力する M/m/L/l/H/h/V/v/C/c/Z/z をすべて解釈し、3次ベジェ曲線を多角形近似する。
    """
    tokens = _PATH_TOKEN_RE.findall(d_attr)
    if not tokens:
        return []

    subpaths: list[list[tuple[float, float]]] = []
    current_pts: list[tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    cmd = ""
    i = 0
    t_vals = np.linspace(0.0, 1.0, bezier_steps + 1)[1:]

    def flush_subpath() -> None:
        nonlocal current_pts
        if len(current_pts) >= 3:
            subpaths.append(current_pts)
        current_pts = []

    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                flush_subpath()
                cx, cy = sx, sy
            continue

        if cmd in ("M", "m"):
            flush_subpath()
            x = float(tok)
            y = float(tokens[i + 1])
            i += 2
            if cmd == "m":
                cx += x
                cy += y
            else:
                cx, cy = x, y
            sx, sy = cx, cy
            current_pts = [(cx * scale_x, cy * scale_y)]
            # M/m に続く座標対は暗黙の L/l として扱う
            cmd = "l" if cmd == "m" else "L"
        elif cmd in ("L", "l"):
            x = float(tok)
            y = float(tokens[i + 1])
            i += 2
            if cmd == "l":
                cx += x
                cy += y
            else:
                cx, cy = x, y
            current_pts.append((cx * scale_x, cy * scale_y))
        elif cmd in ("H", "h"):
            x = float(tok)
            i += 1
            cx = cx + x if cmd == "h" else x
            current_pts.append((cx * scale_x, cy * scale_y))
        elif cmd in ("V", "v"):
            y = float(tok)
            i += 1
            cy = cy + y if cmd == "v" else y
            current_pts.append((cx * scale_x, cy * scale_y))
        elif cmd in ("C", "c"):
            x1, y1 = float(tok), float(tokens[i + 1])
            x2, y2 = float(tokens[i + 2]), float(tokens[i + 3])
            x3, y3 = float(tokens[i + 4]), float(tokens[i + 5])
            i += 6
            if cmd == "c":
                x1, y1 = cx + x1, cy + y1
                x2, y2 = cx + x2, cy + y2
                x3, y3 = cx + x3, cy + y3
            p0x, p0y = cx, cy
            for t in t_vals:
                u = 1.0 - float(t)
                u2 = u * u
                t2 = float(t) * float(t)
                bx = u2 * u * p0x + 3.0 * u2 * float(t) * x1 + 3.0 * u * t2 * x2 + t2 * float(t) * x3
                by = u2 * u * p0y + 3.0 * u2 * float(t) * y1 + 3.0 * u * t2 * y2 + t2 * float(t) * y3
                current_pts.append((bx * scale_x, by * scale_y))
            cx, cy = x3, y3
        else:
            # 未知トークンは安全にスキップ
            i += 1

    flush_subpath()
    return [np.round(np.array(pts, dtype=np.float32)).astype(np.int32) for pts in subpaths]


def rasterize_svg_paths(
    path_ds: Sequence[str],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> np.ndarray:
    """
    vtracerが出力したSVGパス（d属性リスト）を高解像度マスク（uint8, 0〜255）へ再描画する。
    各 <path> 内の複数サブパスを同時に fillPoly へ渡すことで、even-odd ルールにより
    文字の内側の穴（「O」「日」「急」等）を正確にくり抜いて描画する。
    """
    canvas = np.zeros((dst_h, dst_w), dtype=np.uint8)
    if not path_ds or src_w <= 0 or src_h <= 0:
        return canvas

    scale_x = float(dst_w) / float(src_w)
    scale_y = float(dst_h) / float(src_h)
    path_layer = np.zeros((dst_h, dst_w), dtype=np.uint8)

    for d_attr in path_ds:
        polys = _parse_svg_path_subpaths(d_attr, scale_x=scale_x, scale_y=scale_y)
        if not polys:
            continue
        all_pts = np.concatenate(polys, axis=0) if len(polys) > 1 else polys[0]
        bx0 = max(0, int(all_pts[:, 0].min()) - 2)
        by0 = max(0, int(all_pts[:, 1].min()) - 2)
        bx1 = min(dst_w, int(all_pts[:, 0].max()) + 3)
        by1 = min(dst_h, int(all_pts[:, 1].max()) + 3)
        if bx0 >= bx1 or by0 >= by1:
            continue
        # 1つの <path> 内の全サブパスを一括 fillPoly して、奇偶規則で穴を自動反転させる
        path_layer[by0:by1, bx0:bx1].fill(0)
        cv2.fillPoly(path_layer, polys, 255, lineType=cv2.LINE_AA)
        np.maximum(
            canvas[by0:by1, bx0:bx1],
            path_layer[by0:by1, bx0:bx1],
            out=canvas[by0:by1, bx0:bx1],
        )
        path_layer[by0:by1, bx0:bx1].fill(0)

    return canvas


def vector_smooth_label_map(label_hi: np.ndarray, num_classes: int) -> np.ndarray:
    """
    各色クラスの2値マスクを一度 vtracer（splineモード・曲線スムージング強め）で
    ベクター曲線化し、再度高解像度へラスタライズして argmax で排他的なラベルマップを再構築する。
    """
    hi_h, hi_w = label_hi.shape[:2]
    long_edge = max(hi_h, hi_w)
    trace_limit = 2000
    if long_edge > trace_limit:
        scale = float(trace_limit) / float(long_edge)
        trace_w = max(1, int(round(hi_w * scale)))
        trace_h = max(1, int(round(hi_h * scale)))
    else:
        trace_w, trace_h = hi_w, hi_h

    scores = np.zeros((num_classes, hi_h, hi_w), dtype=np.float32)
    for cls_id in range(num_classes):
        cls_mask = np.where(label_hi == cls_id, 255, 0).astype(np.uint8)
        if not np.any(cls_mask):
            continue
        prepared = (
            cv2.resize(cls_mask, (trace_w, trace_h), interpolation=cv2.INTER_NEAREST)
            if (trace_w != hi_w or trace_h != hi_h)
            else cls_mask
        )
        # 曲線スムージング強め（corner_threshold=75, length_threshold=5.0, splice_threshold=55）
        path_ds = _trace_binary_mask_to_paths(
            prepared,
            corner_threshold=75,
            length_threshold=5.0,
            splice_threshold=55,
        )
        if path_ds:
            raster = rasterize_svg_paths(path_ds, trace_w, trace_h, hi_w, hi_h)
            scores[cls_id] = raster.astype(np.float32) / 255.0

    # ベクターで全クラス0になった画素があれば元ラベルを維持する
    has_any = np.max(scores, axis=0) > 0.0
    smoothed = np.argmax(scores, axis=0).astype(np.uint8)
    return np.where(has_any, smoothed, label_hi).astype(np.uint8)


def _build_group_xml(layer_id: str, fill_hex: str, path_ds: Sequence[str]) -> str:
    """指定されたレイヤーID・塗り色・パス一覧からSVGの <g> 要素文字列を生成する。"""
    lines = [f'  <g id="{layer_id}" fill="{fill_hex}" fill-rule="evenodd" stroke="none">']
    for d_attr in path_ds:
        escaped_d = d_attr.replace('"', "&quot;")
        lines.append(f'    <path d="{escaped_d}" />')
    lines.append("  </g>")
    return "\n".join(lines)


def generate_inreta_svg(
    mask_black: np.ndarray | None,
    mask_white: np.ndarray | None,
    type_masks: Sequence[dict[str, Any]] | None,
    width_mm: float,
    height_mm: float,
    black_hex: str = "#000000",
    white_hex: str = "#FFFFFF",
    mirror: bool = False,
    exclude_black: bool = False,
    include_type_colors: bool = True,
) -> dict[str, Any]:
    """
    色別2値マスクから実寸(mm)指定・色別レイヤー分けされたインレタ用SVGを生成する。

    Args:
        mask_black: 黒地マスク（uint8 0/255）。
        mask_white: 白文字マスク（uint8 0/255）。
        type_masks: 種別色マスクのリスト [{"slot_index", "hex", "mask"}, ...]。
        width_mm: SVGの実寸幅(mm)。
        height_mm: SVGの実寸高さ(mm)。
        black_hex: 黒地レイヤーの塗り色HEX。
        white_hex: 白文字レイヤーの塗り色HEX。
        mirror: True の場合、転写シール用に左右反転して出力する。
        exclude_black: True の場合、黒地レイヤーを除外（透過）して白文字等を抜き出す。
        include_type_colors: 種別色レイヤーをSVGに含めるか。

    Returns:
        svg_text, svg_bytes, layers, trace_width_px, trace_height_px。
    """
    if not math.isfinite(width_mm) or not math.isfinite(height_mm) or width_mm <= 0 or height_mm <= 0:
        raise ValueError("SVGの実寸（幅・高さmm）は0より大きい値を指定してください。")

    parse_hex_to_bgr(black_hex)
    parse_hex_to_bgr(white_hex)

    # 基準となるマスクサイズを取得
    ref_mask = mask_white if mask_white is not None else mask_black
    if ref_mask is None and type_masks:
        ref_mask = type_masks[0].get("mask")
    if ref_mask is None or ref_mask.size == 0:
        raise ValueError("SVG生成元のマスク画像が空です。ベタ色リカラー結果を確認してください。")

    src_h, src_w = ref_mask.shape[:2]
    long_edge = max(src_h, src_w)
    if long_edge < MIN_TRACE_LONG_EDGE:
        scale = MIN_TRACE_LONG_EDGE / float(long_edge)
    elif long_edge > MAX_TRACE_LONG_EDGE:
        scale = MAX_TRACE_LONG_EDGE / float(long_edge)
    else:
        scale = 1.0

    trace_w = max(1, int(round(src_w * scale)))
    trace_h = max(1, int(round(src_h * scale)))

    # 出力レイヤー候補を下（背景）→上（文字）の順に構築する
    layer_defs: list[tuple[str, str, np.ndarray]] = []
    if not exclude_black and mask_black is not None and np.any(mask_black):
        layer_defs.append(("layer_black", black_hex, mask_black))

    if include_type_colors and type_masks:
        for idx, tinfo in enumerate(type_masks):
            t_mask = tinfo.get("mask")
            t_hex = str(tinfo.get("hex") or "#E60012")
            parse_hex_to_bgr(t_hex)
            if t_mask is not None and np.any(t_mask):
                slot_num = int(tinfo.get("slot_index", idx)) + 1
                layer_defs.append((f"layer_type_{slot_num}", t_hex, t_mask))

    if mask_white is not None and np.any(mask_white):
        layer_defs.append(("layer_white", white_hex, mask_white))

    groups_xml: list[str] = []
    exported_layers: list[str] = []

    for layer_id, fill_hex, raw_mask in layer_defs:
        prepared = _prepare_trace_mask(raw_mask, trace_w, trace_h)
        if mirror:
            # 反転トグル時はビットマップ自体を水平反転してからトレースし、パス座標をネイティブ反転する
            prepared = cv2.flip(prepared, 1)
        path_ds = _trace_binary_mask_to_paths(prepared)
        if path_ds:
            groups_xml.append(_build_group_xml(layer_id, fill_hex, path_ds))
            exported_layers.append(layer_id)

    if not groups_xml:
        raise ValueError(
            "出力可能なベクターパスが見つかりませんでした。しきい値またはレイヤー設定を見直してください。"
        )

    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
            f'width="{width_mm:g}mm" height="{height_mm:g}mm" '
            f'viewBox="0 0 {trace_w} {trace_h}">'
        ),
        *groups_xml,
        "</svg>",
        "",
    ]
    svg_text = "\n".join(svg_lines)
    svg_bytes = svg_text.encode("utf-8")

    return {
        "svg_text": svg_text,
        "svg_bytes": svg_bytes,
        "layers": exported_layers,
        "trace_width_px": trace_w,
        "trace_height_px": trace_h,
    }
