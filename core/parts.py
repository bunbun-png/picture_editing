# -*- coding: utf-8 -*-
"""
方向幕パーツ（種別・行先）の分割保存および任意組み合わせ合成モジュール。

編集済みの高解像度方向幕画像を背景2分割境界（X座標）で左右に分割し、
「種別（左側）」と「行先（右側）」をローカルの parts/types/ および parts/dests/ に
高解像度PNG・ラベルマップ・メタデータJSONとして保存する。
さらに保存済みパーツ同士を高さ合わせ＋行先幅の自動調整（黒余白補完／トリム／伸縮）で
リアルタイム結合し、PDF・SVG出力パイプラインへ直接渡せる形式で出力する。
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import threading
from typing import Any
from urllib.parse import quote
import uuid

import cv2
import numpy as np

from core.cleansing import (
    DEFAULT_BLACK_HEX,
    DEFAULT_WHITE_HEX,
    LABEL_BLACK,
    LABEL_TYPE_BASE,
    LABEL_WHITE,
    _apply_brush_strokes,
    _detect_split_x,
    parse_hex_to_bgr,
)
from core.perspective import (
    DEFAULT_DPI,
    MAX_DPI,
    MAX_OUTPUT_LONG_EDGE,
    MM_PER_INCH,
    PREVIEW_LONG_EDGE,
)

VALID_PART_KINDS = ("type", "dest")
VALID_DEST_FIT_MODES = ("pad_center", "stretch", "native")

# Windows 禁止ファイル文字を安全な文字へ置換する正規表現
_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')

# パーツ画像・ラベルマップ読み込み用スレッドセーフLRUキャッシュ
_MAX_PART_BUNDLE_CACHE: int = 16
_PART_CACHE_LOCK = threading.Lock()
_PART_BUNDLE_CACHE: OrderedDict[tuple[str, str, int, int, str], dict[str, Any]] = OrderedDict()


def get_parts_subdir(parts_root: Path, kind: str) -> Path:
    """
    パーツ種別（"type" または "dest"）に対応する保存ディレクトリを取得・作成する。
    """
    if kind not in VALID_PART_KINDS:
        raise ValueError("パーツ種別は 'type'（種別）または 'dest'（行先）を指定してください。")
    subdir = parts_root / ("types" if kind == "type" else "dests")
    subdir.mkdir(parents=True, exist_ok=True)
    return subdir


def _sanitize_part_name(name: str) -> tuple[str, str]:
    """
    パーツ表示名を検証し、(表示名, ファイル名用安全なステム) のタプルを返す。
    """
    cleaned = str(name or "").strip()
    if not cleaned:
        raise ValueError("パーツ名を入力してください（例: 通勤特急、渋谷）。")
    if len(cleaned) > 60:
        raise ValueError("パーツ名は60文字以内で入力してください。")

    safe_stem = _UNSAFE_FILENAME_RE.sub("_", cleaned).strip(" .")
    if not safe_stem:
        safe_stem = "part"
    return cleaned, safe_stem


def _write_png_safe(path: Path, img: np.ndarray) -> None:
    """
    日本語パス環境でも安全にPNGを保存するため、cv2.imencode + Path.write_bytes を使用する。
    """
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"PNG画像のエンコードに失敗しました: {path.name}")
    path.write_bytes(buf.tobytes())


def _read_png_safe(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """
    日本語パス環境でも安全にPNGを読み込むため、Path.read_bytes + cv2.imdecode を使用する。
    """
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(raw, flags)
    if img is None:
        raise ValueError(f"パーツ画像を読み込めませんでした: {path.name}")
    return img


def _resize_bgr_quality(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """
    拡大時は INTER_LANCZOS4、縮小時は INTER_AREA を選んで高画質リサイズする。
    """
    src_h, src_w = img.shape[:2]
    if src_w == target_w and src_h == target_h:
        return img.copy()
    interp = cv2.INTER_AREA if (target_w < src_w or target_h < src_h) else cv2.INTER_LANCZOS4
    return cv2.resize(img, (max(1, target_w), max(1, target_h)), interpolation=interp)


def _resize_label_nearest(label_map: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """
    離散クラスIDを保持したままラベルマップをリサイズする（INTER_NEAREST）。
    """
    src_h, src_w = label_map.shape[:2]
    if src_w == target_w and src_h == target_h:
        return label_map.copy()
    return cv2.resize(label_map, (max(1, target_w), max(1, target_h)), interpolation=cv2.INTER_NEAREST)


def build_label_map_from_cleanse(cleanse_res: dict[str, Any]) -> tuple[np.ndarray | None, list[str]]:
    """
    cleanse_image の戻り値から単一チャンネルのラベルマップ (0=黒, 1=白, 2+i=種別色i) と
    種別色HEXリストを再構築する。元色補正モード等でマスクが無い場合は (None, []) を返す。
    """
    mask_black = cleanse_res.get("mask_black")
    mask_white = cleanse_res.get("mask_white")
    type_masks = cleanse_res.get("type_masks") or []

    if mask_black is None or mask_white is None:
        return None, []

    label_map = np.zeros(mask_black.shape[:2], dtype=np.uint8)
    label_map[mask_white > 0] = LABEL_WHITE

    type_hexes: list[str] = []
    for idx, tm in enumerate(type_masks):
        t_mask = tm.get("mask")
        if t_mask is not None:
            label_map[t_mask > 0] = LABEL_TYPE_BASE + idx
        type_hexes.append(str(tm.get("hex") or "#FF6600"))

    return label_map, type_hexes


def detect_split_x_from_cleanse(
    cleanse_res: dict[str, Any],
    split_x_ratio: float | None = None,
    label_map: np.ndarray | None = None,
) -> tuple[int, float]:
    """
    クレンジング済み画像に対する背景2分割の境界X座標（px）と全体幅比率を決定する。

    優先順:
      1. ユーザー指定の split_x_ratio（0.05〜0.95）
      2. cleanse_image が検出した detected_split_x_ratio
      3. 再構築したラベルマップ上の _detect_split_x 自動検出
      4. フォールバック値 0.33
    """
    img = cleanse_res["image_bgr"]
    h, w = img.shape[:2]
    if w < 4:
        raise ValueError("画像幅が小さすぎて左右に分割できません。")

    chosen_ratio: float | None = None
    if split_x_ratio is not None and math.isfinite(split_x_ratio) and 0.05 <= split_x_ratio <= 0.95:
        chosen_ratio = float(split_x_ratio)
    elif cleanse_res.get("detected_split_x_ratio") is not None:
        r = float(cleanse_res["detected_split_x_ratio"])
        if 0.05 <= r <= 0.95:
            chosen_ratio = r
    elif label_map is not None:
        # 一番左領域で占有率が高い種別色を基準に自動検出する
        best_x = _detect_split_x(label_map, LABEL_TYPE_BASE)
        if best_x is not None:
            chosen_ratio = float(best_x) / float(w)

    if chosen_ratio is None:
        chosen_ratio = 0.33

    split_x = int(round(chosen_ratio * float(w)))
    min_x = max(2, int(round(w * 0.05)))
    max_x = min(w - 2, int(round(w * 0.95)))
    split_x = max(min_x, min(max_x, split_x))
    return split_x, round(float(split_x) / float(w), 6)


def _compute_part_bg_and_bbox(
    kind: str,
    part_bgr: np.ndarray,
    part_label: np.ndarray | None,
    black_hex: str,
    white_hex: str,
    type_hexes: list[str],
) -> tuple[list[int], list[int]]:
    """
    分割パーツの代表背景色（BGR）と文字・枠コンテンツのバウンディングボックス [x0, y0, x1, y1] を算出する。
    """
    ph, pw = part_bgr.shape[:2]
    black_bgr = list(parse_hex_to_bgr(black_hex))

    if kind == "dest":
        bg_bgr = black_bgr
    else:
        # 種別パーツ外周2pxの最頻ラベルまたは中央値色を代表背景色とする
        if part_label is not None and ph >= 4 and pw >= 4:
            border_lbls = np.concatenate(
                [
                    part_label[0:2, :].ravel(),
                    part_label[ph - 2 : ph, :].ravel(),
                    part_label[:, 0:2].ravel(),
                    part_label[:, pw - 2 : pw].ravel(),
                ]
            )
            dom_lbl = int(np.argmax(np.bincount(border_lbls.astype(np.int32))))
            if dom_lbl == LABEL_BLACK:
                bg_bgr = black_bgr
            elif dom_lbl == LABEL_WHITE:
                bg_bgr = list(parse_hex_to_bgr(white_hex))
            elif (dom_lbl - LABEL_TYPE_BASE) < len(type_hexes):
                bg_bgr = list(parse_hex_to_bgr(type_hexes[dom_lbl - LABEL_TYPE_BASE]))
            else:
                bg_bgr = black_bgr
        else:
            border_px = np.vstack([part_bgr[0, :], part_bgr[ph - 1, :], part_bgr[:, 0], part_bgr[:, pw - 1]])
            bg_bgr = [int(round(v)) for v in np.median(border_px, axis=0)]

    if kind == "dest" and part_label is not None:
        fg_mask = part_label != LABEL_BLACK
    else:
        bg_arr = np.array(bg_bgr, dtype=np.float32)
        fg_mask = np.linalg.norm(part_bgr.astype(np.float32) - bg_arr, axis=2) > 30.0

    ys, xs = np.where(fg_mask)
    if len(xs) == 0 or len(ys) == 0:
        bbox = [0, 0, pw, ph]
    else:
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    return bg_bgr, bbox


def _invalidate_part_cache(kind: str, part_id: str) -> None:
    """
    指定パーツに対応する _PART_BUNDLE_CACHE のキャッシュを破棄する。
    """
    with _PART_CACHE_LOCK:
        stale_keys = [
            k for k in _PART_BUNDLE_CACHE
            if k[0] == kind and k[1] == part_id
        ]
        for k in stale_keys:
            _PART_BUNDLE_CACHE.pop(k, None)


def _archive_part_files(
    parts_root: Path,
    kind: str,
    part_id: str,
    bucket: str,
    move: bool,
) -> Path | None:
    """
    削除・上書き前のパーツファイル（JSON・PNG・ラベルPNG）を退避フォルダ
    （parts/.trash/ または parts/.backup/）へ移動またはコピーして保護する。
    """
    subdir = get_parts_subdir(parts_root, kind)
    bucket_kind_dir = parts_root / bucket / ("types" if kind == "type" else "dests")
    candidates = [
        subdir / f"{part_id}.json",
        subdir / f"{part_id}.png",
        subdir / f"{part_id}_label.png",
    ]
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        return None

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    dest_dir = bucket_kind_dir / f"{timestamp}_{part_id}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src_path in existing:
        dst_path = dest_dir / src_path.name
        if move:
            shutil.move(str(src_path), str(dst_path))
        else:
            shutil.copy2(str(src_path), str(dst_path))
    return dest_dir


def save_part_from_cleanse(
    parts_root: Path,
    kind: str,
    name: str,
    cleanse_res: dict[str, Any],
    width_mm: float,
    height_mm: float,
    dpi: int,
    black_hex: str = DEFAULT_BLACK_HEX,
    white_hex: str = DEFAULT_WHITE_HEX,
    split_x_ratio: float | None = None,
    overwrite_part_id: str | None = None,
    overwrite_same_name: bool = True,
) -> dict[str, Any]:
    """
    現在の編集済み高解像度画像（およびラベルマップ）を左右境界で分割し、
    指定された種別（"type"）または行先（"dest"）としてローカル保存（または上書き更新）する。
    """
    display_name, safe_stem = _sanitize_part_name(name)
    subdir = get_parts_subdir(parts_root, kind)

    full_bgr = cleanse_res["image_bgr"]
    full_h, full_w = full_bgr.shape[:2]
    label_map, type_hexes = build_label_map_from_cleanse(cleanse_res)

    split_x, used_split_ratio = detect_split_x_from_cleanse(
        cleanse_res, split_x_ratio=split_x_ratio, label_map=label_map
    )

    if kind == "type":
        part_bgr = full_bgr[:, :split_x].copy()
        part_label = label_map[:, :split_x].copy() if label_map is not None else None
    else:
        part_bgr = full_bgr[:, split_x:].copy()
        part_label = label_map[:, split_x:].copy() if label_map is not None else None

    part_h, part_w = part_bgr.shape[:2]
    if part_w < 2 or part_h < 2:
        raise ValueError("分割後のパーツサイズが小さすぎます。境界X位置を見直してください。")

    bg_bgr, content_bbox = _compute_part_bg_and_bbox(
        kind=kind,
        part_bgr=part_bgr,
        part_label=part_label,
        black_hex=black_hex,
        white_hex=white_hex,
        type_hexes=type_hexes,
    )

    # 上書き対象IDの決定（明示ID優先 → 同名自動上書き → 新規作成）
    overwritten = False
    existing_created_at: str | None = None
    target_id_raw = str(overwrite_part_id or "").strip()
    if target_id_raw:
        safe_overwrite_id = Path(target_id_raw).name
        if not safe_overwrite_id or safe_overwrite_id != target_id_raw:
            raise ValueError("不正な上書き対象パーツIDが指定されました。")
        target_meta_path = (subdir / f"{safe_overwrite_id}.json").resolve()
        if target_meta_path.parent != subdir.resolve() or not target_meta_path.is_file():
            raise FileNotFoundError(f"上書き対象のパーツ（{target_id_raw}）が見つかりません。")
        part_id = safe_overwrite_id
        overwritten = True
        try:
            old_meta = json.loads(target_meta_path.read_text(encoding="utf-8"))
            existing_created_at = old_meta.get("created_at")
        except Exception:
            pass
    else:
        matched_id: str | None = None
        if overwrite_same_name:
            for meta_path_cand in sorted(subdir.glob("*.json")):
                try:
                    cand_meta = json.loads(meta_path_cand.read_text(encoding="utf-8"))
                    if str(cand_meta.get("name") or "").strip() == display_name:
                        matched_id = meta_path_cand.stem
                        existing_created_at = cand_meta.get("created_at")
                        break
                except Exception:
                    continue
        if matched_id:
            part_id = matched_id
            overwritten = True
        else:
            part_id = f"{safe_stem}_{uuid.uuid4().hex[:8]}"

    if overwritten:
        _archive_part_files(parts_root, kind, part_id, bucket=".backup", move=False)

    png_path = subdir / f"{part_id}.png"
    lbl_path = subdir / f"{part_id}_label.png"
    meta_path = subdir / f"{part_id}.json"

    _write_png_safe(png_path, part_bgr)
    if part_label is not None:
        _write_png_safe(lbl_path, part_label)
    elif lbl_path.is_file():
        lbl_path.unlink()

    now_iso = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "id": part_id,
        "kind": kind,
        "name": display_name,
        "width_px": int(part_w),
        "height_px": int(part_h),
        "aspect_ratio": round(float(part_w) / float(part_h), 6),
        "width_ratio": round(float(part_w) / float(full_w), 6),
        "split_x_ratio": used_split_ratio,
        "source_width_mm": float(width_mm),
        "source_height_mm": float(height_mm),
        "dpi": int(dpi),
        "black_hex": str(black_hex).upper(),
        "white_hex": str(white_hex).upper(),
        "type_hexes": [h.upper() for h in type_hexes],
        "bg_bgr": bg_bgr,
        "content_bbox": content_bbox,
        "has_label_map": part_label is not None,
        "created_at": existing_created_at or now_iso,
        "updated_at": now_iso,
    }
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    _invalidate_part_cache(kind, part_id)

    mtime_ns = png_path.stat().st_mtime_ns
    return {
        **metadata,
        "overwritten": overwritten,
        "image_url": f"/api/parts/image/{kind}/{quote(part_id)}?v={mtime_ns}",
    }


def list_parts(parts_root: Path) -> dict[str, list[dict[str, Any]]]:
    """
    保存済みの種別パーツ一覧・行先パーツ一覧を新しい順で返す。
    """
    result: dict[str, list[dict[str, Any]]] = {"types": [], "dests": []}
    for kind, key in (("type", "types"), ("dest", "dests")):
        subdir = get_parts_subdir(parts_root, kind)
        items: list[dict[str, Any]] = []
        for meta_path in subdir.glob("*.json"):
            part_id = meta_path.stem
            png_path = subdir / f"{part_id}.png"
            if not png_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                mtime_ns = png_path.stat().st_mtime_ns
                meta["image_url"] = f"/api/parts/image/{kind}/{quote(part_id)}?v={mtime_ns}"
                items.append(meta)
            except Exception:
                continue
        items.sort(key=lambda m: str(m.get("updated_at") or m.get("created_at") or ""), reverse=True)
        result[key] = items
    return result


def get_part_image_path(parts_root: Path, kind: str, part_id: str) -> Path:
    """
    ディレクトリトラバーサルを防ぎつつ、指定パーツのPNGファイルパスを返す。
    """
    subdir = get_parts_subdir(parts_root, kind)
    safe_id = Path(str(part_id or "")).name
    if not safe_id or safe_id != part_id:
        raise ValueError("不正なパーツIDが指定されました。")
    png_path = (subdir / f"{safe_id}.png").resolve()
    if png_path.parent != subdir.resolve() or not png_path.is_file():
        raise FileNotFoundError("指定されたパーツ画像が見つかりません。")
    return png_path


def delete_part(parts_root: Path, kind: str, part_id: str) -> None:
    """
    指定された種別または行先パーツ（PNG・ラベルマップ・JSON）をゴミ箱（.trash）へ退避する。
    """
    subdir = get_parts_subdir(parts_root, kind)
    safe_id = Path(str(part_id or "")).name
    if not safe_id or safe_id != part_id:
        raise ValueError("不正なパーツIDが指定されました。")

    meta_path = (subdir / f"{safe_id}.json").resolve()
    if meta_path.parent != subdir.resolve() or not meta_path.is_file():
        raise FileNotFoundError("削除対象のパーツが見つかりません。")

    _archive_part_files(parts_root, kind, safe_id, bucket=".trash", move=True)
    _invalidate_part_cache(kind, safe_id)


def _load_part_bundle(parts_root: Path, kind: str, part_id: str) -> dict[str, Any]:
    """
    指定パーツのメタデータ・BGR画像・ラベルマップを読み込む（LRUキャッシュ付き）。
    """
    subdir = get_parts_subdir(parts_root, kind)
    safe_id = Path(str(part_id or "")).name
    if not safe_id or safe_id != part_id:
        raise ValueError("不正なパーツIDが指定されました。")

    meta_path = (subdir / f"{safe_id}.json").resolve()
    png_path = (subdir / f"{safe_id}.png").resolve()
    if meta_path.parent != subdir.resolve() or not meta_path.is_file() or not png_path.is_file():
        label_jp = "種別" if kind == "type" else "行先"
        raise FileNotFoundError(f"指定された{label_jp}パーツ（{part_id}）が見つかりません。")

    meta_mtime_ns = meta_path.stat().st_mtime_ns
    png_mtime_ns = png_path.stat().st_mtime_ns
    cache_key = (kind, safe_id, meta_mtime_ns, png_mtime_ns, str(subdir.resolve()))

    with _PART_CACHE_LOCK:
        cached = _PART_BUNDLE_CACHE.get(cache_key)
        if cached is not None:
            _PART_BUNDLE_CACHE.move_to_end(cache_key)
            return cached

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bgr = _read_png_safe(png_path, cv2.IMREAD_COLOR)

    lbl_path = subdir / f"{safe_id}_label.png"
    if lbl_path.is_file():
        label_map = _read_png_safe(lbl_path, cv2.IMREAD_UNCHANGED)
        if label_map.ndim == 3:
            label_map = label_map[:, :, 0]
    else:
        label_map = _quantize_bgr_to_labels(
            bgr=bgr,
            black_hex=str(meta.get("black_hex") or DEFAULT_BLACK_HEX),
            white_hex=str(meta.get("white_hex") or DEFAULT_WHITE_HEX),
            type_hexes=list(meta.get("type_hexes") or []),
        )

    bundle = {"meta": meta, "bgr": bgr, "label_map": label_map}
    with _PART_CACHE_LOCK:
        _PART_BUNDLE_CACHE[cache_key] = bundle
        _PART_BUNDLE_CACHE.move_to_end(cache_key)
        while len(_PART_BUNDLE_CACHE) > _MAX_PART_BUNDLE_CACHE:
            _PART_BUNDLE_CACHE.popitem(last=False)

    return bundle


def _quantize_bgr_to_labels(
    bgr: np.ndarray,
    black_hex: str,
    white_hex: str,
    type_hexes: list[str],
) -> np.ndarray:
    """
    ラベルマップPNGが存在しない場合（元色保存時など）のフォールバック量子化。
    """
    palette: list[tuple[int, int, int]] = [
        parse_hex_to_bgr(black_hex),
        parse_hex_to_bgr(white_hex),
    ]
    for hx in type_hexes:
        palette.append(parse_hex_to_bgr(hx))

    pal_arr = np.array(palette, dtype=np.float32)  # (C, 3)
    img_f = bgr.astype(np.float32)[:, :, None, :]
    dists = np.sum((img_f - pal_arr[None, None, :, :]) ** 2, axis=3)
    return np.argmin(dists, axis=2).astype(np.uint8)


def _compute_canvas_dimensions(
    width_mm: float,
    height_mm: float,
    dpi: int,
    preview: bool,
) -> tuple[int, int]:
    """
    指定mm・DPIから出力（またはプレビュー）用の目標キャンバスピクセルサイズ (w, h) を計算する。
    """
    raw_w = (width_mm / MM_PER_INCH) * float(dpi)
    raw_h = (height_mm / MM_PER_INCH) * float(dpi)

    # 出力時は極小文字の視認性を保つため長辺最低1200pxを確保する
    if not preview:
        long_raw = max(raw_w, raw_h)
        if 0 < long_raw < 1200.0:
            scale = 1200.0 / long_raw
            raw_w *= scale
            raw_h *= scale

    target_w = max(2, int(round(raw_w)))
    target_h = max(2, int(round(raw_h)))

    cap = PREVIEW_LONG_EDGE if preview else MAX_OUTPUT_LONG_EDGE
    long_edge = max(target_w, target_h)
    if long_edge > cap:
        s = float(cap) / float(long_edge)
        target_w = max(2, int(round(target_w * s)))
        target_h = max(2, int(round(target_h * s)))

    return target_w, target_h


def _place_dest_into_slot(
    dest_bgr: np.ndarray,
    dest_label: np.ndarray,
    dest_meta: dict[str, Any],
    slot_w: int,
    target_h: int,
    fit_mode: str,
    dest_offset_x: float,
    bg_bgr: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, str]:
    """
    行先パーツを幅の異なる宛先スロット (target_h, slot_w) へ配置する。

    - "stretch": スロット幅いっぱいに単純リサイズする。
    - "native": 高さを揃えた行先パーツ固有幅でそのまま配置する。
    - "pad_center": 文字のアスペクト比を極力崩さず、黒余白の補完または過剰黒余白のトリムで幅を合わせる。
    """
    dh, dw = dest_bgr.shape[:2]
    aspect_d = float(dw) / float(max(1, dh))

    if fit_mode == "stretch":
        return (
            _resize_bgr_quality(dest_bgr, slot_w, target_h),
            _resize_label_nearest(dest_label, slot_w, target_h),
            "幅フィット（伸縮）",
        )

    if fit_mode == "native":
        return (
            _resize_bgr_quality(dest_bgr, slot_w, target_h),
            _resize_label_nearest(dest_label, slot_w, target_h),
            "原寸連結（全体幅自動）",
        )

    # pad_center（推奨）: 行先文字のアスペクト比維持を優先し、黒余白で幅差を吸収する
    native_dw = max(2, int(round(float(target_h) * aspect_d)))
    slot_bgr = np.full((target_h, slot_w, 3), bg_bgr, dtype=np.uint8)
    slot_lbl = np.full((target_h, slot_w), LABEL_BLACK, dtype=np.uint8)

    dest_scaled_bgr = _resize_bgr_quality(dest_bgr, native_dw, target_h)
    dest_scaled_lbl = _resize_label_nearest(dest_label, native_dw, target_h)

    shift_px = int(round(dest_offset_x * float(slot_w)))

    if native_dw <= slot_w:
        # 余白が足りない分を左右黒地で補完し、中央（＋オフセット）へ配置する
        x_dst = (slot_w - native_dw) // 2 + shift_px
        x_dst = max(0, min(slot_w - native_dw, x_dst))
        slot_bgr[:, x_dst : x_dst + native_dw] = dest_scaled_bgr
        slot_lbl[:, x_dst : x_dst + native_dw] = dest_scaled_lbl
        return slot_bgr, slot_lbl, "文字比率維持・黒余白補完"

    # native_dw > slot_w の場合: まず左右の過剰な黒余白を削れるか確認する
    raw_bbox = dest_meta.get("content_bbox") or [0, 0, dw, dh]
    cx0_orig = max(0, min(dw - 1, int(raw_bbox[0])))
    cx1_orig = max(cx0_orig + 1, min(dw, int(raw_bbox[2])))
    scale_x = float(native_dw) / float(max(1, dw))
    cx0_s = max(0, min(native_dw - 1, int(math.floor(cx0_orig * scale_x))))
    cx1_s = max(cx0_s + 1, min(native_dw, int(math.ceil(cx1_orig * scale_x))))
    content_w = cx1_s - cx0_s
    min_pad = max(4, int(round(slot_w * 0.02)))

    if content_w <= (slot_w - 2 * min_pad):
        # コンテンツ中心を基準に slot_w 分だけ切り出して黒余白をトリムする（文字潰れゼロ）
        content_center = 0.5 * float(cx0_s + cx1_s)
        crop_x0 = int(round(content_center - float(slot_w) * 0.5)) - shift_px
        # コンテンツが欠けない範囲にクランプする
        min_crop_x0 = max(0, cx1_s + min_pad - slot_w)
        max_crop_x0 = min(native_dw - slot_w, cx0_s - min_pad)
        if min_crop_x0 <= max_crop_x0:
            crop_x0 = max(min_crop_x0, min(max_crop_x0, crop_x0))
        else:
            crop_x0 = max(0, min(native_dw - slot_w, crop_x0))

        slot_bgr[:, :] = dest_scaled_bgr[:, crop_x0 : crop_x0 + slot_w]
        slot_lbl[:, :] = dest_scaled_lbl[:, crop_x0 : crop_x0 + slot_w]
        return slot_bgr, slot_lbl, "文字比率維持・黒余白トリム"

    # 行先文字自体がスロット幅より広い長大駅名（例: 元町・中華街を狭い枠へ入れる場合）は
    # コンテンツ範囲だけを左右最小余白内に収めて安全にフィットさせる
    avail_w = max(2, slot_w - 2 * min_pad)
    cropped_bgr = dest_scaled_bgr[:, cx0_s:cx1_s]
    cropped_lbl = dest_scaled_lbl[:, cx0_s:cx1_s]
    fitted_bgr = _resize_bgr_quality(cropped_bgr, avail_w, target_h)
    fitted_lbl = _resize_label_nearest(cropped_lbl, avail_w, target_h)
    x_dst = max(0, min(slot_w - avail_w, min_pad + shift_px))
    slot_bgr[:, x_dst : x_dst + avail_w] = fitted_bgr
    slot_lbl[:, x_dst : x_dst + avail_w] = fitted_lbl
    return slot_bgr, slot_lbl, "文字幅自動フィット"


def _remap_part_labels(
    part_label: np.ndarray,
    part_type_hexes: list[str],
    merged_hexes: list[str],
    hex_to_idx: dict[str, int],
) -> np.ndarray:
    """
    パーツごとの種別色ラベルID (2, 3, ...) を合成後の統合パレットIDへ再マッピングする。
    """
    out = np.zeros_like(part_label, dtype=np.uint8)
    out[part_label == LABEL_WHITE] = LABEL_WHITE

    for src_slot_idx, raw_hex in enumerate(part_type_hexes):
        src_id = LABEL_TYPE_BASE + src_slot_idx
        norm_hex = str(raw_hex).upper()
        if norm_hex not in hex_to_idx:
            hex_to_idx[norm_hex] = len(merged_hexes)
            merged_hexes.append(norm_hex)
        dst_id = LABEL_TYPE_BASE + hex_to_idx[norm_hex]
        out[part_label == src_id] = dst_id

    return out


def compose_parts(
    parts_root: Path,
    type_part_id: str,
    dest_part_id: str,
    width_mm: float = 80.0,
    height_mm: float = 25.0,
    dpi: int = DEFAULT_DPI,
    type_width_ratio: float | None = None,
    seam_offset_px: int = 0,
    dest_fit_mode: str = "pad_center",
    dest_offset_x: float = 0.0,
    preview: bool = True,
) -> dict[str, Any]:
    """
    保存済みの種別パーツと行先パーツを高さ合わせで横に結合し、
    プレビュー画像・色別2値マスク（PDF / SVG 出力対応）・実寸情報を返す。
    """
    if not math.isfinite(width_mm) or not math.isfinite(height_mm) or width_mm <= 0 or height_mm <= 0:
        raise ValueError("合成サイズ（幅・高さmm）は0より大きい値を指定してください。")
    if not (1 <= int(dpi) <= MAX_DPI):
        raise ValueError(f"DPIは 1〜{MAX_DPI} の範囲で指定してください。")
    if dest_fit_mode not in VALID_DEST_FIT_MODES:
        raise ValueError("行先幅調整モードは 'pad_center' / 'stretch' / 'native' のいずれかを指定してください。")
    if not (-60 <= int(seam_offset_px) <= 60):
        raise ValueError("境界継ぎ目オフセットは -60〜+60 px の範囲で指定してください。")
    if not (-0.25 <= float(dest_offset_x) <= 0.25):
        raise ValueError("行先位置オフセットは -0.25〜+0.25 の範囲で指定してください。")
    if type_width_ratio is not None and not (0.15 <= float(type_width_ratio) <= 0.55):
        raise ValueError("種別幅比率は 0.15〜0.55（15%〜55%）の範囲で指定してください。")

    type_bundle = _load_part_bundle(parts_root, "type", type_part_id)
    dest_bundle = _load_part_bundle(parts_root, "dest", dest_part_id)

    t_bgr = type_bundle["bgr"]
    t_lbl = type_bundle["label_map"]
    t_meta = type_bundle["meta"]
    d_bgr = dest_bundle["bgr"]
    d_lbl = dest_bundle["label_map"]
    d_meta = dest_bundle["meta"]

    th, tw = t_bgr.shape[:2]
    dh, dw = d_bgr.shape[:2]
    aspect_t = float(tw) / float(max(1, th))
    aspect_d = float(dw) / float(max(1, dh))

    base_w, base_h = _compute_canvas_dimensions(width_mm, height_mm, int(dpi), preview=preview)

    if dest_fit_mode == "native":
        # 高さを基準に行先パーツの固有比率幅をそのまま保ち、全体幅を自動計算する
        target_h = base_h
        type_w = max(8, int(round(float(target_h) * aspect_t)))
        dest_slot_w = max(8, int(round(float(target_h) * aspect_d)))
        seam_delta = int(round(float(seam_offset_px) * (float(target_h) / 300.0)))
        if seam_delta != 0:
            new_tw = max(8, type_w + seam_delta)
            new_dw = max(8, dest_slot_w - (new_tw - type_w))
            type_w, dest_slot_w = new_tw, new_dw

        total_w = type_w + dest_slot_w
        cap = PREVIEW_LONG_EDGE if preview else MAX_OUTPUT_LONG_EDGE
        if max(total_w, target_h) > cap:
            s = float(cap) / float(max(total_w, target_h))
            target_h = max(8, int(round(float(target_h) * s)))
            type_w = max(4, int(round(float(type_w) * s)))
            dest_slot_w = max(4, int(round(float(dest_slot_w) * s)))
            total_w = type_w + dest_slot_w

        composed_width_mm = round(float(height_mm) * (float(total_w) / float(max(1, target_h))), 2)
    else:
        target_h = base_h
        total_w = base_w
        if type_width_ratio is not None:
            base_type_w = int(round(float(total_w) * float(type_width_ratio)))
        else:
            base_type_w = int(round(float(target_h) * aspect_t))
        seam_delta = int(round(float(seam_offset_px) * (float(total_w) / 1000.0)))
        type_w = max(int(round(total_w * 0.12)), min(int(round(total_w * 0.65)), base_type_w + seam_delta))
        dest_slot_w = max(2, total_w - type_w)
        composed_width_mm = float(width_mm)

    # 左側（種別）配置
    left_bgr = _resize_bgr_quality(t_bgr, type_w, target_h)
    left_lbl = _resize_label_nearest(t_lbl, type_w, target_h)

    black_hex = str(d_meta.get("black_hex") or t_meta.get("black_hex") or DEFAULT_BLACK_HEX).upper()
    white_hex = str(t_meta.get("white_hex") or d_meta.get("white_hex") or DEFAULT_WHITE_HEX).upper()
    black_bgr = parse_hex_to_bgr(black_hex)

    # 右側（行先）配置（可変幅対応）
    right_bgr, right_lbl, dest_action = _place_dest_into_slot(
        dest_bgr=d_bgr,
        dest_label=d_lbl,
        dest_meta=d_meta,
        slot_w=dest_slot_w,
        target_h=target_h,
        fit_mode=dest_fit_mode,
        dest_offset_x=float(dest_offset_x),
        bg_bgr=black_bgr,
    )

    composed_bgr = np.hstack([left_bgr, right_bgr])

    # 両パーツのラベルIDを統合パレットへマージしてPDF/SVG出力可能なマスクを生成する
    merged_hexes: list[str] = []
    hex_to_idx: dict[str, int] = {}
    left_remapped = _remap_part_labels(left_lbl, list(t_meta.get("type_hexes") or []), merged_hexes, hex_to_idx)
    right_remapped = _remap_part_labels(right_lbl, list(d_meta.get("type_hexes") or []), merged_hexes, hex_to_idx)
    composed_label = np.hstack([left_remapped, right_remapped])

    total_pixels = float(composed_label.size) if composed_label.size > 0 else 1.0
    if preview:
        num_classes = LABEL_TYPE_BASE + len(merged_hexes)
        counts = np.bincount(composed_label.ravel(), minlength=num_classes)
        type_ratio_list = [
            round(float(counts[LABEL_TYPE_BASE + idx]) / total_pixels * 100.0, 2)
            for idx in range(len(merged_hexes))
        ]
        type_total = sum(int(counts[LABEL_TYPE_BASE + idx]) for idx in range(len(merged_hexes)))
        layer_ratios = {
            "black": round(float(counts[LABEL_BLACK]) / total_pixels * 100.0, 2),
            "white": round(float(counts[LABEL_WHITE]) / total_pixels * 100.0, 2),
            "type": round(float(type_total) / total_pixels * 100.0, 2),
            "types": type_ratio_list,
        }
        mask_black = None
        mask_white = None
        mask_type = None
        type_masks: list[dict[str, Any]] = []
    else:
        mask_black = np.where(composed_label == LABEL_BLACK, 255, 0).astype(np.uint8)
        mask_white = np.where(composed_label == LABEL_WHITE, 255, 0).astype(np.uint8)

        type_masks = []
        mask_type = np.zeros((target_h, total_w), dtype=np.uint8)
        type_ratio_list = []

        for idx, hex_code in enumerate(merged_hexes):
            t_mask = np.where(composed_label == (LABEL_TYPE_BASE + idx), 255, 0).astype(np.uint8)
            mask_type = np.maximum(mask_type, t_mask)
            t_ratio = round(float(np.count_nonzero(t_mask)) / total_pixels * 100.0, 2)
            type_ratio_list.append(t_ratio)
            type_masks.append({"slot_index": idx, "hex": hex_code, "mask": t_mask})

        layer_ratios = {
            "black": round(float(np.count_nonzero(mask_black)) / total_pixels * 100.0, 2),
            "white": round(float(np.count_nonzero(mask_white)) / total_pixels * 100.0, 2),
            "type": round(float(np.count_nonzero(mask_type)) / total_pixels * 100.0, 2),
            "types": type_ratio_list,
        }

    return {
        "image_bgr": composed_bgr,
        "mask_black": mask_black,
        "mask_white": mask_white,
        "mask_type": mask_type,
        "type_masks": type_masks,
        "layer_ratios": layer_ratios,
        "black_hex": black_hex,
        "white_hex": white_hex,
        "output_width_px": int(total_w),
        "output_height_px": int(target_h),
        "composed_width_mm": float(composed_width_mm),
        "composed_height_mm": float(height_mm),
        "type_width_ratio_used": round(float(type_w) / float(max(1, total_w)), 4),
        "dest_action": dest_action,
        "type_name": str(t_meta.get("name") or type_part_id),
        "dest_name": str(d_meta.get("name") or dest_part_id),
    }


def _validate_edit_overlays(
    region_overrides: list[dict[str, Any]] | None,
    brush_strokes: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    単体パーツ編集時用の区域指定・手動レタッチ（ブラシ／図形）バリデーション。
    """
    parsed_overrides: list[dict[str, Any]] = []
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
        parsed_overrides.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "target": target, "scope": scope})

    parsed_brushes: list[dict[str, Any]] = []
    for br in (brush_strokes or []):
        b_kind = str(br.get("kind") or "stroke")
        if b_kind not in ("stroke", "rounded_rect", "fill_rect"):
            raise ValueError("手動レタッチの操作種別(kind)が不正です。")
        b_target = str(br.get("target") or "white")
        if b_target not in ("black", "white", "type_0", "type_1", "erase"):
            raise ValueError("手動ブラシの描画色(target)が不正です。")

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
                parsed_brushes.append({"kind": "fill_rect", "rect": [rx0, ry0, rx1, ry1], "target": b_target})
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
            norm_pts = [
                [max(0.0, min(1.0, float(p[0]))), max(0.0, min(1.0, float(p[1])))]
                for p in raw_pts
                if len(p) == 2
            ]
            if norm_pts:
                parsed_brushes.append(
                    {"kind": "stroke", "points": norm_pts, "radius_px": b_radius, "target": b_target}
                )

    return parsed_overrides, parsed_brushes


def render_single_part_edit(
    part_bundle: dict[str, Any],
    black_hex: str = DEFAULT_BLACK_HEX,
    white_hex: str = DEFAULT_WHITE_HEX,
    type_hexes: list[str] | None = None,
    region_overrides: list[dict[str, Any]] | None = None,
    brush_strokes: list[dict[str, Any]] | None = None,
    preview: bool = True,
    build_masks: bool = False,
) -> dict[str, Any]:
    """
    保存済みパーツ（種別または行先単体）を分割せずそのままの解像度で読み込み、
    色変更・区域上書き・手動ブラシ／図形レタッチを適用した画像を生成する。
    """
    meta = part_bundle["meta"]
    label_map = part_bundle["label_map"].copy()
    ph, pw = label_map.shape[:2]

    eff_type_hexes = [str(hx).upper() for hx in (meta.get("type_hexes") or [])]
    if type_hexes:
        for idx, hx in enumerate(type_hexes):
            norm_hx = str(hx).upper()
            if idx < len(eff_type_hexes):
                eff_type_hexes[idx] = norm_hx
            else:
                eff_type_hexes.append(norm_hx)

    slot_to_label = {idx: LABEL_TYPE_BASE + idx for idx in range(len(eff_type_hexes))}
    parsed_overrides, parsed_brushes = _validate_edit_overlays(region_overrides, brush_strokes)

    for ov in parsed_overrides:
        px0 = max(0, min(pw - 1, int(round(ov["x0"] * pw))))
        py0 = max(0, min(ph - 1, int(round(ov["y0"] * ph))))
        px1 = max(px0 + 1, min(pw, int(round(ov["x1"] * pw))))
        py1 = max(py0 + 1, min(ph, int(round(ov["y1"] * ph))))
        target = ov["target"]
        if target == "black":
            t_lbl = LABEL_BLACK
        elif target == "white":
            t_lbl = LABEL_WHITE
        else:
            slot_num = int(target.split("_")[1])
            if slot_num not in slot_to_label:
                continue
            t_lbl = slot_to_label[slot_num]
        sub_roi = label_map[py0:py1, px0:px1]
        if ov["scope"] == "type":
            m = sub_roi >= LABEL_TYPE_BASE
        elif ov["scope"] == "non_white":
            m = sub_roi != LABEL_WHITE
        else:
            m = np.ones_like(sub_roi, dtype=bool)
        sub_roi[m] = t_lbl

    if parsed_brushes:
        label_map = _apply_brush_strokes(label_map, parsed_brushes, slot_to_label)

    black_bgr = parse_hex_to_bgr(black_hex)
    white_bgr = parse_hex_to_bgr(white_hex)
    full_bgr = np.empty((ph, pw, 3), dtype=np.uint8)
    full_bgr[label_map == LABEL_BLACK] = black_bgr
    full_bgr[label_map == LABEL_WHITE] = white_bgr
    for idx, hx in enumerate(eff_type_hexes):
        lbl_id = LABEL_TYPE_BASE + idx
        if np.any(label_map == lbl_id):
            full_bgr[label_map == lbl_id] = parse_hex_to_bgr(hx)

    total_pixels = float(label_map.size) if label_map.size > 0 else 1.0
    num_classes = LABEL_TYPE_BASE + len(eff_type_hexes)
    counts = np.bincount(label_map.ravel(), minlength=num_classes)
    type_ratio_list = [
        round(float(counts[LABEL_TYPE_BASE + i]) / total_pixels * 100.0, 2)
        for i in range(len(eff_type_hexes))
    ]
    type_total = sum(int(counts[LABEL_TYPE_BASE + i]) for i in range(len(eff_type_hexes)))
    layer_ratios = {
        "black": round(float(counts[LABEL_BLACK]) / total_pixels * 100.0, 2),
        "white": round(float(counts[LABEL_WHITE]) / total_pixels * 100.0, 2),
        "type": round(float(type_total) / total_pixels * 100.0, 2),
        "types": type_ratio_list,
    }

    mask_black = None
    mask_white = None
    mask_type = None
    type_masks: list[dict[str, Any]] = []
    if build_masks:
        mask_black = np.where(label_map == LABEL_BLACK, 255, 0).astype(np.uint8)
        mask_white = np.where(label_map == LABEL_WHITE, 255, 0).astype(np.uint8)
        mask_type = np.zeros((ph, pw), dtype=np.uint8)
        for idx, hx in enumerate(eff_type_hexes):
            t_mask = np.where(label_map == (LABEL_TYPE_BASE + idx), 255, 0).astype(np.uint8)
            if np.any(t_mask):
                mask_type = np.maximum(mask_type, t_mask)
                type_masks.append({"slot_index": idx, "hex": hx, "mask": t_mask})

    if preview and max(ph, pw) > PREVIEW_LONG_EDGE:
        s = float(PREVIEW_LONG_EDGE) / float(max(ph, pw))
        out_w = max(2, int(round(pw * s)))
        out_h = max(2, int(round(ph * s)))
        out_bgr = _resize_bgr_quality(full_bgr, out_w, out_h)
    else:
        out_bgr = full_bgr
        out_w, out_h = pw, ph

    return {
        "image_bgr": out_bgr,
        "full_bgr": full_bgr,
        "label_map": label_map,
        "type_hexes": eff_type_hexes,
        "mask_black": mask_black,
        "mask_white": mask_white,
        "mask_type": mask_type,
        "type_masks": type_masks,
        "layer_ratios": layer_ratios,
        "output_width_px": int(out_w),
        "output_height_px": int(out_h),
        "source_width_px": int(pw),
        "source_height_px": int(ph),
    }


def save_edited_single_part(
    parts_root: Path,
    kind: str,
    name: str,
    part_bgr: np.ndarray,
    part_label: np.ndarray,
    orig_meta: dict[str, Any],
    black_hex: str,
    white_hex: str,
    type_hexes: list[str],
    overwrite_part_id: str | None = None,
    overwrite_same_name: bool = True,
) -> dict[str, Any]:
    """
    単体パーツ編集モードでレタッチしたパーツ全体を（左右分割せずに）保存・上書き更新する。
    """
    display_name, safe_stem = _sanitize_part_name(name)
    subdir = get_parts_subdir(parts_root, kind)
    part_h, part_w = part_bgr.shape[:2]

    # 実際にパーツ内で使用されている種別色ラベルだけをメタデータへ保持する
    used_type_hexes: list[str] = []
    remapped_label = np.zeros_like(part_label, dtype=np.uint8)
    remapped_label[part_label == LABEL_WHITE] = LABEL_WHITE
    for idx, hx in enumerate(type_hexes):
        src_id = LABEL_TYPE_BASE + idx
        m = part_label == src_id
        if np.any(m):
            dst_id = LABEL_TYPE_BASE + len(used_type_hexes)
            remapped_label[m] = dst_id
            used_type_hexes.append(str(hx).upper())

    bg_bgr, content_bbox = _compute_part_bg_and_bbox(
        kind=kind,
        part_bgr=part_bgr,
        part_label=remapped_label,
        black_hex=black_hex,
        white_hex=white_hex,
        type_hexes=used_type_hexes,
    )

    overwritten = False
    existing_created_at: str | None = None
    target_id_raw = str(overwrite_part_id or "").strip()
    if target_id_raw:
        safe_overwrite_id = Path(target_id_raw).name
        if not safe_overwrite_id or safe_overwrite_id != target_id_raw:
            raise ValueError("不正な上書き対象パーツIDが指定されました。")
        target_meta_path = (subdir / f"{safe_overwrite_id}.json").resolve()
        if target_meta_path.parent != subdir.resolve() or not target_meta_path.is_file():
            raise FileNotFoundError(f"上書き対象のパーツ（{target_id_raw}）が見つかりません。")
        part_id = safe_overwrite_id
        overwritten = True
        try:
            old_meta = json.loads(target_meta_path.read_text(encoding="utf-8"))
            existing_created_at = old_meta.get("created_at")
        except Exception:
            pass
    else:
        matched_id: str | None = None
        if overwrite_same_name:
            for meta_path_cand in sorted(subdir.glob("*.json")):
                try:
                    cand_meta = json.loads(meta_path_cand.read_text(encoding="utf-8"))
                    if str(cand_meta.get("name") or "").strip() == display_name:
                        matched_id = meta_path_cand.stem
                        existing_created_at = cand_meta.get("created_at")
                        break
                except Exception:
                    continue
        if matched_id:
            part_id = matched_id
            overwritten = True
        else:
            part_id = f"{safe_stem}_{uuid.uuid4().hex[:8]}"

    if overwritten:
        _archive_part_files(parts_root, kind, part_id, bucket=".backup", move=False)

    png_path = subdir / f"{part_id}.png"
    lbl_path = subdir / f"{part_id}_label.png"
    meta_path = subdir / f"{part_id}.json"

    _write_png_safe(png_path, part_bgr)
    _write_png_safe(lbl_path, remapped_label)

    now_iso = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "id": part_id,
        "kind": kind,
        "name": display_name,
        "width_px": int(part_w),
        "height_px": int(part_h),
        "aspect_ratio": round(float(part_w) / float(max(1, part_h)), 6),
        "width_ratio": float(orig_meta.get("width_ratio") or 0.5),
        "split_x_ratio": float(orig_meta.get("split_x_ratio") or 0.33),
        "source_width_mm": float(orig_meta.get("source_width_mm") or 80.0),
        "source_height_mm": float(orig_meta.get("source_height_mm") or 25.0),
        "dpi": int(orig_meta.get("dpi") or DEFAULT_DPI),
        "black_hex": str(black_hex).upper(),
        "white_hex": str(white_hex).upper(),
        "type_hexes": used_type_hexes,
        "bg_bgr": bg_bgr,
        "content_bbox": content_bbox,
        "has_label_map": True,
        "created_at": existing_created_at or now_iso,
        "updated_at": now_iso,
    }
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    _invalidate_part_cache(kind, part_id)

    mtime_ns = png_path.stat().st_mtime_ns
    return {
        **metadata,
        "overwritten": overwritten,
        "image_url": f"/api/parts/image/{kind}/{quote(part_id)}?v={mtime_ns}",
    }
