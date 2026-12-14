# -*- coding: utf-8 -*-
"""
中心線（スケルトン）トレース＋丸端ストローク再描画モジュール（実験的モード）。

文字マスクに対して Zhang-Suen 細線化で幅1pxの骨格を抽出し、
1) 短いノイズ枝（ヒゲ）の枝刈り（pruning）
2) 中心線グラフからポリライン列への変換・Douglas-Peucker平滑化・±5°水平垂直スナップ
3) 距離変換に基づく文字太さ自動推定（または手動ストローク幅指定）
4) プレビュー用の丸端ストローク再描画 ＆ SVG用の stroke-linecap="round" パス出力
を行う。
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np

# 8近傍ビット重み（上=P2, 右上=P3, 右=P4, 右下=P5, 下=P6, 左下=P7, 左=P8, 左上=P9）
_NEIGHBOR_KERNEL = np.array(
    [
        [128, 1, 2],
        [64, 0, 4],
        [32, 16, 8],
    ],
    dtype=np.uint16,
)

# 8近傍の方向オフセット (dy, dx)
_DIRS_8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


def _build_zhang_suen_luts() -> tuple[np.ndarray, np.ndarray]:
    """Zhang-Suen 細線化の Step1 / Step2 削除判定用 256要素 LUT を事前構築する。"""
    lut1 = np.zeros(256, dtype=bool)
    lut2 = np.zeros(256, dtype=bool)
    for code in range(256):
        # bits[0..7] = P2..P9
        p = [(code >> i) & 1 for i in range(8)]
        b_cnt = sum(p)
        if b_cnt < 2 or b_cnt > 6:
            continue
        # 0 -> 1 の遷移回数 A(P1)
        a_cnt = 0
        for i in range(8):
            if p[i] == 0 and p[(i + 1) % 8] == 1:
                a_cnt += 1
        if a_cnt != 1:
            continue
        # Step 1: P2*P4*P6 == 0 and P4*P6*P8 == 0
        if (p[0] * p[2] * p[4] == 0) and (p[2] * p[4] * p[6] == 0):
            lut1[code] = True
        # Step 2: P2*P4*P8 == 0 and P2*P6*P8 == 0
        if (p[0] * p[2] * p[6] == 0) and (p[0] * p[4] * p[6] == 0):
            lut2[code] = True
    return lut1, lut2


_ZS_LUT1, _ZS_LUT2 = _build_zhang_suen_luts()


def zhang_suen_thinning(mask_u8: np.ndarray, max_iters: int = 80) -> np.ndarray:
    """
    2値マスク（前景>0）に対して Zhang-Suen 法でトポロジーを保った幅1pxの細線化を行う。
    """
    if mask_u8 is None or mask_u8.size == 0 or not np.any(mask_u8):
        return np.zeros_like(mask_u8, dtype=np.uint8)

    # 1px外枠パディングを入れて境界の近傍参照を安全にする
    work = np.pad((mask_u8 > 0).astype(np.uint8), ((1, 1), (1, 1)), mode="constant")

    for _ in range(max_iters):
        changed = False
        for lut in (_ZS_LUT1, _ZS_LUT2):
            codes = cv2.filter2D(
                work.astype(np.uint16), ddepth=cv2.CV_16U, kernel=_NEIGHBOR_KERNEL, borderType=cv2.BORDER_CONSTANT
            )
            remove_mask = (work > 0) & lut[codes]
            if np.any(remove_mask):
                work[remove_mask] = 0
                changed = True
        if not changed:
            break

    return (work[1:-1, 1:-1] * 255).astype(np.uint8)


def prune_skeleton(skel_u8: np.ndarray, prune_length: int) -> np.ndarray:
    """
    細線化で生じる短いヒゲ（分岐点に接続した端点長 <= prune_length px の枝）を除去する。
    独立した短い画（ピリオドや点画など、分岐点に繋がっていない成分）は保護する。
    """
    if prune_length <= 0 or not np.any(skel_u8):
        return skel_u8

    h, w = skel_u8.shape[:2]
    grid = (skel_u8 > 0).astype(np.uint8)
    deg_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)

    # 短いヒゲは端点から1pxずつ削除する方式よりも分岐点までトレースして一括判定する方が安全
    for _ in range(10):
        deg = cv2.filter2D(grid, ddepth=cv2.CV_8U, kernel=deg_kernel, borderType=cv2.BORDER_CONSTANT)
        endpoints = np.argwhere((grid > 0) & (deg == 1))
        if len(endpoints) == 0:
            break

        removed_any = False
        for ey, ex in endpoints:
            if grid[ey, ex] == 0:
                continue
            branch: list[tuple[int, int]] = [(int(ey), int(ex))]
            cy, cx = int(ey), int(ex)
            py, px = -1, -1
            hit_junction = False

            for _step in range(prune_length + 1):
                nbrs = []
                for dy, dx in _DIRS_8:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and grid[ny, nx] > 0:
                        if (ny, nx) != (py, px):
                            nbrs.append((ny, nx))
                if len(nbrs) == 0:
                    break
                if len(nbrs) >= 2:
                    # 既に現在位置が分岐点の手前で複数分岐に到達
                    hit_junction = True
                    break
                ny, nx = nbrs[0]
                if deg[ny, nx] >= 3:
                    hit_junction = True
                    break
                branch.append((ny, nx))
                py, px = cy, cx
                cy, cx = ny, nx

            if hit_junction and len(branch) <= prune_length:
                for by, bx in branch:
                    grid[by, bx] = 0
                removed_any = True

        if not removed_any:
            break

    return (grid * 255).astype(np.uint8)


def _snap_polyline_hv(pts: np.ndarray, angle_deg: float = 5.0, min_seg_len: float = 4.0) -> np.ndarray:
    """
    長さ min_seg_len 以上の線分について、水平・垂直から ±angle_deg 以内の傾きを
    完全な水平・垂直方向へスナップする。
    """
    if len(pts) < 2:
        return pts
    out = pts.astype(np.float32).copy()
    tan_thresh = math.tan(math.radians(angle_deg))

    for i in range(len(out) - 1):
        x0, y0 = out[i]
        x1, y1 = out[i + 1]
        dx = x1 - x0
        dy = y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len < min_seg_len:
            continue
        if abs(dy) <= abs(dx) * tan_thresh:
            mid_y = 0.5 * (y0 + y1)
            out[i, 1] = mid_y
            out[i + 1, 1] = mid_y
        elif abs(dx) <= abs(dy) * tan_thresh:
            mid_x = 0.5 * (x0 + x1)
            out[i, 0] = mid_x
            out[i + 1, 0] = mid_x
    return out


def extract_centerline_polylines(
    skel_u8: np.ndarray,
    approx_eps: float = 1.6,
    snap_hv: bool = True,
) -> list[tuple[np.ndarray, bool]]:
    """
    幅1pxのスケルトン画像から中心線ポリラインのリストを抽出する。
    各要素は (points_xy float32 shape=(N,2), is_closed bool)。
    """
    if skel_u8 is None or not np.any(skel_u8):
        return []

    h, w = skel_u8.shape[:2]
    grid = (skel_u8 > 0).astype(np.uint8)
    deg_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = cv2.filter2D(grid, ddepth=cv2.CV_8U, kernel=deg_kernel, borderType=cv2.BORDER_CONSTANT)

    # 8近傍の無向エッジ集合を構築し、重複トレースを防ぎながら全パスを追跡する
    pixels = np.argwhere(grid > 0)
    pixel_set = {(int(y), int(x)) for y, x in pixels}
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    def norm_edge(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a <= b else (b, a)

    def get_neighbors(pt: tuple[int, int]) -> list[tuple[int, int]]:
        y, x = pt
        res: list[tuple[int, int]] = []
        # 4近傍を優先してから斜め4近傍を見ると階段状の余計なエッジを取りにくい
        for dy, dx in ((-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1)):
            nb = (y + dy, x + dx)
            if nb in pixel_set:
                res.append(nb)
        return res

    raw_paths: list[tuple[list[tuple[int, int]], bool]] = []

    # 1. 端点 (deg == 1) および 分岐点 (deg >= 3) を起点にパスを辿る
    nodes = [pt for pt in sorted(pixel_set) if deg[pt[0], pt[1]] != 2]
    node_set = set(nodes)

    for start in nodes:
        for nb in get_neighbors(start):
            edge = norm_edge(start, nb)
            if edge in visited_edges:
                continue
            visited_edges.add(edge)
            path = [start, nb]
            prev = start
            curr = nb
            while curr not in node_set:
                next_cands = [
                    nxt for nxt in get_neighbors(curr) if nxt != prev and norm_edge(curr, nxt) not in visited_edges
                ]
                if not next_cands:
                    break
                nxt = next_cands[0]
                visited_edges.add(norm_edge(curr, nxt))
                path.append(nxt)
                prev = curr
                curr = nxt
            is_closed = len(path) >= 3 and path[0] == path[-1]
            raw_paths.append((path, is_closed))

    # 2. 孤立点 (deg == 0) を1点パスとして保存（ピリオド等）
    for pt in sorted(pixel_set):
        if deg[pt[0], pt[1]] == 0:
            raw_paths.append(([pt], False))

    # 3. すべて deg == 2 の純粋な閉ループ（「O」「口」「日」の外枠など）を抽出
    for start in sorted(pixel_set):
        if deg[start[0], start[1]] != 2:
            continue
        nbrs = [nb for nb in get_neighbors(start) if norm_edge(start, nb) not in visited_edges]
        if not nbrs:
            continue
        nb = nbrs[0]
        visited_edges.add(norm_edge(start, nb))
        path = [start, nb]
        prev = start
        curr = nb
        closed = False
        while True:
            next_cands = [
                nxt for nxt in get_neighbors(curr) if nxt != prev and norm_edge(curr, nxt) not in visited_edges
            ]
            if not next_cands:
                # 始点へ戻れる場合はループ閉じ
                if start in get_neighbors(curr) and len(path) >= 3:
                    visited_edges.add(norm_edge(curr, start))
                    closed = True
                break
            nxt = next_cands[0]
            visited_edges.add(norm_edge(curr, nxt))
            path.append(nxt)
            prev = curr
            curr = nxt
            if curr == start:
                closed = True
                break
        raw_paths.append((path, closed))

    # ポリラインを (x, y) 座標へ変換し、Douglas-Peucker平滑化＋±5°スナップを適用
    result: list[tuple[np.ndarray, bool]] = []
    for pts_yx, is_closed in raw_paths:
        xy = np.array([[float(x), float(y)] for (y, x) in pts_yx], dtype=np.float32)
        if len(xy) >= 3:
            approx = cv2.approxPolyDP(xy.reshape(-1, 1, 2), epsilon=approx_eps, closed=is_closed)
            xy = approx.reshape(-1, 2).astype(np.float32)
        if snap_hv and len(xy) >= 2:
            xy = _snap_polyline_hv(xy, angle_deg=5.0, min_seg_len=4.0)
        if len(xy) >= 1:
            result.append((xy, is_closed))

    return result


def polylines_to_svg_path_d(polylines: Sequence[tuple[np.ndarray, bool]]) -> list[str]:
    """
    中心線ポリライン列を SVG の滑らかな 2次ベジェ曲線（M ... Q ...）パス d 文字列へ変換する。
    端点・折り返し点を滑らかに繋ぐため、中点法による2次スプライン補間を行う。
    """
    d_list: list[str] = []
    for pts, is_closed in polylines:
        n = len(pts)
        if n == 0:
            continue
        if n == 1:
            # 1点（ピリオド等）は長さ0の線分として round linecap で丸点を描画
            x, y = pts[0]
            d_list.append(f"M {x:.2f},{y:.2f} L {x + 0.01:.2f},{y:.2f}")
            continue
        if n == 2:
            x0, y0 = pts[0]
            x1, y1 = pts[1]
            if is_closed:
                d_list.append(f"M {x0:.2f},{y0:.2f} L {x1:.2f},{y1:.2f} Z")
            else:
                d_list.append(f"M {x0:.2f},{y0:.2f} L {x1:.2f},{y1:.2f}")
            continue

        # 3点以上: 2次ベジェ中点補間で角が丸く滑らかな中心線曲線にする
        if is_closed:
            m0x = 0.5 * (pts[-1, 0] + pts[0, 0])
            m0y = 0.5 * (pts[-1, 1] + pts[0, 1])
            segs = [f"M {m0x:.2f},{m0y:.2f}"]
            for i in range(n):
                p = pts[i]
                p_nxt = pts[(i + 1) % n]
                mx = 0.5 * (p[0] + p_nxt[0])
                my = 0.5 * (p[1] + p_nxt[1])
                segs.append(f"Q {p[0]:.2f},{p[1]:.2f} {mx:.2f},{my:.2f}")
            segs.append("Z")
            d_list.append(" ".join(segs))
        else:
            segs = [f"M {pts[0, 0]:.2f},{pts[0, 1]:.2f}"]
            if n == 3:
                segs.append(f"Q {pts[1, 0]:.2f},{pts[1, 1]:.2f} {pts[2, 0]:.2f},{pts[2, 1]:.2f}")
            else:
                m_first_x = 0.5 * (pts[0, 0] + pts[1, 0])
                m_first_y = 0.5 * (pts[0, 1] + pts[1, 1])
                segs.append(f"L {m_first_x:.2f},{m_first_y:.2f}")
                for i in range(1, n - 2):
                    mx = 0.5 * (pts[i, 0] + pts[i + 1, 0])
                    my = 0.5 * (pts[i, 1] + pts[i + 1, 1])
                    segs.append(f"Q {pts[i, 0]:.2f},{pts[i, 1]:.2f} {mx:.2f},{my:.2f}")
                segs.append(
                    f"Q {pts[-2, 0]:.2f},{pts[-2, 1]:.2f} {pts[-1, 0]:.2f},{pts[-1, 1]:.2f}"
                )
            d_list.append(" ".join(segs))

    return d_list


def _estimate_stroke_width_for_component(
    comp_mask_u8: np.ndarray,
    skel_u8: np.ndarray,
) -> float:
    """
    距離変換を用いて連結成分の元の文字線幅（2 * 最大内接半径の中央値）を自動推定する。
    """
    dist = cv2.distanceTransform(comp_mask_u8, cv2.DIST_L2, 5)
    skel_vals = dist[skel_u8 > 0]
    if skel_vals.size == 0:
        max_r = float(dist.max())
        return max(2.0, max_r * 2.0)
    # 細線化中心線上の距離値の中央値 × 2 が元の線幅に一致する
    med_r = float(np.median(skel_vals))
    return max(2.0, med_r * 2.0)


def build_skeleton_layers(
    label_hi: np.ndarray,
    paint_types: Sequence[dict[str, Any]],
    black_hex: str,
    white_hex: str,
    prune_length: int = 8,
    snap_hv: bool = True,
    auto_width: bool = True,
    width_scale: float = 1.0,
    white_width_1000: float = 14.0,
    type_width_1000: float = 10.0,
    small_ratio: float = 0.55,
) -> dict[str, Any]:
    """
    高解像度ラベルマップ（label_hi）から背景ベタ領域と文字中心線ストローク群を分離・抽出する。
    プレビュー描画および SVG 出力の双方で共有する中間構造を返す。
    """
    hi_h, hi_w = label_hi.shape[:2]
    long_edge = max(hi_h, hi_w)
    # スケルトン抽出は速度と骨格精度のバランスが良い長辺 1400px 基準で行う
    skel_long_limit = 1400
    if long_edge > skel_long_limit:
        s_scale = float(skel_long_limit) / float(long_edge)
        sw = max(32, int(round(hi_w * s_scale)))
        sh = max(32, int(round(hi_h * s_scale)))
        label_skel = cv2.resize(label_hi, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        s_scale = 1.0
        sw, sh = hi_w, hi_h
        label_skel = label_hi

    px_scale_to_1000 = 1000.0 / float(max(sw, sh))
    # 背景ベタ（外枠や角丸白板など）か文字ストロークかを判定する線幅上限（高さの約11%より太い塊は背景ベタとみなす）
    max_stroke_radius = max(14.0, float(sh) * 0.055)
    # 漢字（大きい文字）と英字/小文字（高さが短辺の24%未満）を判定する境界高さ
    small_char_h_thresh = float(sh) * 0.24

    layers: list[dict[str, Any]] = []

    # 1. 黒地は常に背景ベタレイヤーとして登録
    black_bg = np.where(label_hi == 0, 255, 0).astype(np.uint8)
    if np.any(black_bg):
        layers.append(
            {
                "layer_id": "layer_black",
                "role": "black",
                "hex": black_hex,
                "bg_mask_hi": black_bg,
                "strokes": [],
            }
        )

    # 2. 種別色（1, 2, ...）および 白（LABEL_WHITE=1）の連結成分を「背景ベタ」と「文字ストローク」へ分離
    class_entries: list[tuple[int, str, str, str]] = []
    for idx, tspec in enumerate(paint_types):
        slot_num = int(tspec.get("slot_index", idx)) + 1
        class_entries.append((int(tspec["label_id"]), f"layer_type_{slot_num}", "type", str(tspec["hex"])))
    class_entries.append((1, "layer_white", "white", white_hex))

    for cls_id, layer_id, role, fill_hex in class_entries:
        cls_mask_hi = np.where(label_hi == cls_id, 255, 0).astype(np.uint8)
        if not np.any(cls_mask_hi):
            continue

        cls_mask_s = np.where(label_skel == cls_id, 255, 0).astype(np.uint8)
        bg_mask_s = np.zeros((sh, sw), dtype=np.uint8)
        strokes: list[dict[str, Any]] = []

        n_comp, comp_labels, comp_stats, _ = cv2.connectedComponentsWithStats(cls_mask_s, connectivity=8)
        for cid in range(1, n_comp):
            area = float(comp_stats[cid, cv2.CC_STAT_AREA])
            if area < 4.0:
                continue
            bx = int(comp_stats[cid, cv2.CC_STAT_LEFT])
            by = int(comp_stats[cid, cv2.CC_STAT_TOP])
            bw = int(comp_stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(comp_stats[cid, cv2.CC_STAT_HEIGHT])

            comp_sub = np.where(comp_labels[by : by + bh, bx : bx + bw] == cid, 255, 0).astype(np.uint8)
            dist_sub = cv2.distanceTransform(comp_sub, cv2.DIST_L2, 5)
            max_radius = float(dist_sub.max())

            # 画像端に沿って帯状に広がる大面積塊・太い塊は背景ベタとして扱う（文字は細長いストローク）
            touches_border = bx <= 2 or by <= 2 or (bx + bw) >= (sw - 2) or (by + bh) >= (sh - 2)
            is_background_fill = (
                max_radius > max_stroke_radius
                or area > float(sw * sh) * 0.08
                or (touches_border and area > float(sw * sh) * 0.015)
            )

            if is_background_fill:
                bg_mask_s[by : by + bh, bx : bx + bw] = np.maximum(
                    bg_mask_s[by : by + bh, bx : bx + bw], comp_sub
                )
                continue

            # 文字ストローク成分: 周囲2px余裕を持たせて Zhang-Suen 細線化＋枝刈りを実行
            pad = 2
            comp_padded = np.pad(comp_sub, ((pad, pad), (pad, pad)), mode="constant")
            skel_padded = zhang_suen_thinning(comp_padded)
            pruned_padded = prune_skeleton(skel_padded, prune_length=prune_length)
            skel_sub = pruned_padded[pad:-pad, pad:-pad]

            polylines_local = extract_centerline_polylines(skel_sub, approx_eps=1.8, snap_hv=snap_hv)
            if not polylines_local:
                continue

            # ローカル座標 -> 全体スケルトン座標 -> 高解像度座標へ変換
            polylines_skel: list[tuple[np.ndarray, bool]] = []
            for pts, is_closed in polylines_local:
                g_pts = pts.copy()
                g_pts[:, 0] += float(bx)
                g_pts[:, 1] += float(by)
                polylines_skel.append((g_pts, is_closed))

            if auto_width:
                est_w_s = _estimate_stroke_width_for_component(comp_sub, skel_sub)
                stroke_w_s = max(1.5, est_w_s * float(width_scale))
            else:
                base_w_1000 = white_width_1000 if role == "white" else type_width_1000
                if bh < small_char_h_thresh:
                    base_w_1000 = base_w_1000 * float(small_ratio)
                stroke_w_s = max(1.5, float(base_w_1000) / px_scale_to_1000)

            strokes.append(
                {
                    "polylines_skel": polylines_skel,
                    "stroke_width_skel": stroke_w_s,
                }
            )

        # 背景ベタがある場合は高解像度マスクも補完し、上層文字をくり抜いていた穴を埋めて
        # ストロークを細くした際に下地色（黒など）が隙間から覗くのを防ぐ
        bg_mask_hi = (
            cv2.resize(bg_mask_s, (hi_w, hi_h), interpolation=cv2.INTER_NEAREST)
            if (sw != hi_w or sh != hi_h)
            else bg_mask_s
        )
        if np.any(bg_mask_hi):
            bg_mask_hi = cv2.bitwise_and(bg_mask_hi, cls_mask_hi)
            # 外輪郭の内部を塗りつぶすことで、白角丸枠内の文字くり抜き穴をベタ白で埋める
            filled_bg = np.zeros_like(bg_mask_hi)
            contours, _ = cv2.findContours(bg_mask_hi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(filled_bg, contours, -1, 255, thickness=cv2.FILLED)
                bg_mask_hi = filled_bg

        layers.append(
            {
                "layer_id": layer_id,
                "role": role,
                "hex": fill_hex,
                "bg_mask_hi": bg_mask_hi,
                "strokes": strokes,
            }
        )

    # レイヤー描画順: 背景ベタが下の層で描かれ、文字ストロークが必ず上の層で描かれるようにする
    # （白角丸枠(bg)の上に種別色文字ストロークが乗るため、背景ベタ全層 -> 文字ストローク全層の順で重ねる）
    return {
        "layers": layers,
        "skel_width": sw,
        "skel_height": sh,
        "hi_width": hi_w,
        "hi_height": hi_h,
    }


def _hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    cleaned = hex_str.strip()
    return (int(cleaned[5:7], 16), int(cleaned[3:5], 16), int(cleaned[1:3], 16))


def _eval_quadratic_bezier_points(pts: np.ndarray, is_closed: bool, steps: int = 6) -> np.ndarray:
    """2次ベジェ中点補間でポリラインを滑らかな高密度点列へ展開する。"""
    n = len(pts)
    if n <= 2:
        return pts
    out: list[tuple[float, float]] = []
    t_vals = np.linspace(0.0, 1.0, steps + 1)

    if is_closed:
        curr_start = 0.5 * (pts[-1] + pts[0])
        for i in range(n):
            ctrl = pts[i]
            nxt = pts[(i + 1) % n]
            end = 0.5 * (ctrl + nxt)
            for t in t_vals:
                u = 1.0 - float(t)
                p = (u * u) * curr_start + (2.0 * u * float(t)) * ctrl + (float(t) * float(t)) * end
                out.append((float(p[0]), float(p[1])))
            curr_start = end
    else:
        out.append((float(pts[0, 0]), float(pts[0, 1])))
        if n == 3:
            for t in t_vals[1:]:
                u = 1.0 - float(t)
                p = (u * u) * pts[0] + (2.0 * u * float(t)) * pts[1] + (float(t) * float(t)) * pts[2]
                out.append((float(p[0]), float(p[1])))
        else:
            curr_start = 0.5 * (pts[0] + pts[1])
            out.append((float(curr_start[0]), float(curr_start[1])))
            for i in range(1, n - 2):
                ctrl = pts[i]
                end = 0.5 * (pts[i] + pts[i + 1])
                for t in t_vals[1:]:
                    u = 1.0 - float(t)
                    p = (u * u) * curr_start + (2.0 * u * float(t)) * ctrl + (float(t) * float(t)) * end
                    out.append((float(p[0]), float(p[1])))
                curr_start = end
            end_last = pts[-1]
            ctrl_last = pts[-2]
            for t in t_vals[1:]:
                u = 1.0 - float(t)
                p = (u * u) * curr_start + (2.0 * u * float(t)) * ctrl_last + (float(t) * float(t)) * end_last
                out.append((float(p[0]), float(p[1])))

    return np.array(out, dtype=np.float32)


def render_skeleton_preview(
    skeleton_data: dict[str, Any],
    out_w: int,
    out_h: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    背景ベタと丸端ストローク（stroke-linecap="round" 相当）を高解像度キャンバスへ描画し、
    (出力BGR画像, レイヤー別2値マスク辞書) を返す。
    """
    hi_w = int(skeleton_data["hi_width"])
    hi_h = int(skeleton_data["hi_height"])
    sw = int(skeleton_data["skel_width"])
    sh = int(skeleton_data["skel_height"])
    sx = float(hi_w) / float(sw)
    sy = float(hi_h) / float(sh)
    w_scale = 0.5 * (sx + sy)

    canvas_hi = np.zeros((hi_h, hi_w, 3), dtype=np.uint8)
    layer_masks_hi: dict[str, np.ndarray] = {
        layer["layer_id"]: np.zeros((hi_h, hi_w), dtype=np.uint8)
        for layer in skeleton_data["layers"]
    }

    # パス1: 背景ベタ（黒地 -> 種別色背景枠 -> 白角丸枠）をすべて先に下地として塗る
    for layer in skeleton_data["layers"]:
        layer_id = layer["layer_id"]
        bgr = _hex_to_bgr(layer["hex"])
        bg_mask = layer["bg_mask_hi"]
        if bg_mask is not None and np.any(bg_mask):
            canvas_hi[bg_mask > 0] = bgr
            layer_masks_hi[layer_id][bg_mask > 0] = 255

    # パス2: 文字中心線ストローク（丸端・丸結合）を下地の上に重ね描画する
    for layer in skeleton_data["layers"]:
        layer_id = layer["layer_id"]
        bgr = _hex_to_bgr(layer["hex"])
        layer_mask = layer_masks_hi[layer_id]

        for st in layer["strokes"]:
            stroke_w_hi = max(2, int(round(float(st["stroke_width_skel"]) * w_scale)))
            radius = max(1, stroke_w_hi // 2)
            for pts_s, is_closed in st["polylines_skel"]:
                pts_hi = pts_s.copy()
                pts_hi[:, 0] *= sx
                pts_hi[:, 1] *= sy
                dense_pts = _eval_quadratic_bezier_points(pts_hi, is_closed=is_closed, steps=6)

                if len(dense_pts) == 1:
                    cx, cy = int(round(dense_pts[0, 0])), int(round(dense_pts[0, 1]))
                    cv2.circle(canvas_hi, (cx, cy), radius, bgr, thickness=-1, lineType=cv2.LINE_AA)
                    cv2.circle(layer_mask, (cx, cy), radius, 255, thickness=-1)
                else:
                    ip = np.round(dense_pts).astype(np.int32)
                    cv2.polylines(
                        canvas_hi,
                        [ip],
                        isClosed=is_closed,
                        color=bgr,
                        thickness=stroke_w_hi,
                        lineType=cv2.LINE_AA,
                    )
                    cv2.polylines(
                        layer_mask,
                        [ip],
                        isClosed=is_closed,
                        color=255,
                        thickness=stroke_w_hi,
                    )
                    # LINE_AA のポリライン端部を丸端にするため始点・終点に円を描画
                    if not is_closed:
                        for end_pt in (ip[0], ip[-1]):
                            cv2.circle(
                                canvas_hi,
                                (int(end_pt[0]), int(end_pt[1])),
                                radius,
                                bgr,
                                thickness=-1,
                                lineType=cv2.LINE_AA,
                            )
                            cv2.circle(
                                layer_mask,
                                (int(end_pt[0]), int(end_pt[1])),
                                radius,
                                255,
                                thickness=-1,
                            )

    out_bgr = (
        cv2.resize(canvas_hi, (out_w, out_h), interpolation=cv2.INTER_AREA)
        if (hi_w != out_w or hi_h != out_h)
        else canvas_hi
    )
    out_masks: dict[str, np.ndarray] = {}
    for lid, m_hi in layer_masks_hi.items():
        out_masks[lid] = (
            cv2.resize(m_hi, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
            if (hi_w != out_w or hi_h != out_h)
            else m_hi
        )

    return out_bgr, out_masks
