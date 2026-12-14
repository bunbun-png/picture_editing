# -*- coding: utf-8 -*-
"""
方向幕ステッカー・インレタ生成ツール FastAPI サーバー（Phase 1）。

静的HTMLの配信、ローカルフォルダ内画像の列挙・取得、
および4隅座標に基づく台形補正APIを提供する。
"""

from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path
import sys
import threading
from typing import Optional
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from core.cleansing import (
    DEFAULT_BLACK_HEX,
    DEFAULT_BW_THRESHOLD,
    DEFAULT_COLOR_DISTANCE_THRESHOLD,
    DEFAULT_DENOISE_STRENGTH,
    DEFAULT_EDGE_SMOOTH,
    DEFAULT_EDGE_TRIM_PX,
    DEFAULT_RENDER_MODE,
    DEFAULT_ROUND_PEN_CLOSE,
    DEFAULT_ROUND_PEN_K,
    DEFAULT_TYPE_HEX,
    DEFAULT_WHITE_DETECT_MODE,
    DEFAULT_WHITE_HEX,
    DEFAULT_WHITE_MAX_SATURATION,
    cleanse_image,
    normalize_illumination_and_contrast,
)
from core.export_pdf import generate_sticker_pdf
from core.export_svg import generate_inreta_svg
from core.parts import (
    _load_part_bundle,
    compose_parts,
    delete_part,
    get_part_image_path,
    get_parts_subdir,
    list_parts,
    render_single_part_edit,
    save_edited_single_part,
    save_part_from_cleanse,
)
from core.perspective import (
    DEFAULT_DPI,
    MAX_OUTPUT_LONG_EDGE,
    decode_image_bytes,
    encode_png_base64,
    warp_perspective_image,
)

# プロジェクトルートと各ディレクトリのパス定義（PyInstaller実行時は .exe 配置先を基準にする）
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
    RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", BASE_DIR)).resolve()
else:
    BASE_DIR = Path(__file__).resolve().parent
    RESOURCE_DIR = BASE_DIR

STATIC_DIR = RESOURCE_DIR / "static"
OUTPUT_DIR = BASE_DIR / "output"
_env_parts_dir = os.environ.get("DIRECTION_SIGN_PARTS_DIR", "").strip()
PARTS_DIR = Path(_env_parts_dir).resolve() if _env_parts_dir else (BASE_DIR / "parts")

# 許可する画像拡張子
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# スライダー操作のリアルタイムプレビュー高速化用セッションキャッシュ（最大4件保持）
MAX_PREVIEW_CACHE = 4
PREVIEW_LOCK = threading.Lock()
PREVIEW_CACHE: OrderedDict[str, dict] = OrderedDict()

# 起動時に必要なディレクトリを確実に作成する
STATIC_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
get_parts_subdir(PARTS_DIR, "type")
get_parts_subdir(PARTS_DIR, "dest")

app = FastAPI(title="方向幕ステッカー・インレタ生成ツール")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class TypeColorSpec(BaseModel):
    """複数種別色（2色幕など）を指定するための色スロット設定。"""

    picked_rgb: Optional[list[int]] = None
    target_hex: str = DEFAULT_TYPE_HEX
    threshold: Optional[int] = None


class RegionOverrideSpec(BaseModel):
    """プレビュー上の矩形区域指定による色変更設定（0.0〜1.0の正規化座標）。"""

    x0: float
    y0: float
    x1: float
    y1: float
    target: str = "type_0"
    scope: str = "type"


class BrushStrokeSpec(BaseModel):
    """プレビューCanvas上の手動レタッチ（ブラシ／直線／角丸枠／矩形塗りつぶし／消しゴム）設定。"""

    kind: str = "stroke"
    points: list[list[float]] = []
    radius_px: float = 6.0
    target: str = "white"
    rect: Optional[list[float]] = None
    stroke_width_px: float = 6.0
    corner_radius_px: float = 18.0
    filled: bool = False


class CleanseRequest(BaseModel):
    """テカリ除去・色クレンジングAPIの入力モデル。"""

    session_id: str
    mode: str = "recolor"
    bw_threshold: int = DEFAULT_BW_THRESHOLD
    color_distance_threshold: int = DEFAULT_COLOR_DISTANCE_THRESHOLD
    denoise_strength: int = DEFAULT_DENOISE_STRENGTH
    edge_smooth: int = DEFAULT_EDGE_SMOOTH
    black_hex: str = DEFAULT_BLACK_HEX
    white_hex: str = DEFAULT_WHITE_HEX
    type_hex: str = DEFAULT_TYPE_HEX
    picked_rgb: Optional[list[int]] = None
    type_colors: Optional[list[TypeColorSpec]] = None
    unify_type_components: bool = True
    region_overrides: Optional[list[RegionOverrideSpec]] = None
    edge_trim_px: int = DEFAULT_EDGE_TRIM_PX
    white_edge_adjust: float = 0.0
    type1_edge_adjust: float = 0.0
    type2_edge_adjust: float = 0.0
    vector_smooth: bool = False
    straight_split: bool = False
    split_x_ratio: Optional[float] = None
    redraw_rounded_box: bool = False
    render_mode: str = DEFAULT_RENDER_MODE
    round_pen_k: float = DEFAULT_ROUND_PEN_K
    round_pen_close: float = DEFAULT_ROUND_PEN_CLOSE
    white_detect_mode: str = DEFAULT_WHITE_DETECT_MODE
    white_max_saturation: int = DEFAULT_WHITE_MAX_SATURATION
    brush_strokes: Optional[list[BrushStrokeSpec]] = None


class ExportPdfRequest(CleanseRequest):
    """ステッカー / デカール用PDF出力リクエストモデル。"""

    paper_size: str = "A4"
    paper_width_mm: Optional[float] = None
    paper_height_mm: Optional[float] = None
    auto_fill: bool = True
    copy_count: int = 1
    gap_mm: float = 3.0
    show_crop_marks: bool = True


class ExportSvgRequest(CleanseRequest):
    """インレタ / カッティング用SVG出力リクエストモデル。"""

    mirror: bool = False
    exclude_black: bool = False
    include_type_colors: bool = True


class SavePartRequest(CleanseRequest):
    """現在の編集済み画像を種別（左）または行先（右）パーツとして保存・上書きするリクエストモデル。"""

    kind: str
    name: str
    overwrite_part_id: Optional[str] = None
    overwrite_same_name: bool = True


class LoadPartEditRequest(BaseModel):
    """保存済みパーツ（種別または行先）を編集画面へ読み込むリクエストモデル。"""

    kind: str
    part_id: str


class ComposePartsRequest(BaseModel):
    """保存済み種別パーツと行先パーツを合成するためのリクエストモデル。"""

    type_part_id: str
    dest_part_id: str
    width_mm: float = 80.0
    height_mm: float = 25.0
    dpi: int = DEFAULT_DPI
    type_width_ratio: Optional[float] = None
    seam_offset_px: int = 0
    dest_fit_mode: str = "pad_center"
    dest_offset_x: float = 0.0


class ComposeExportPdfRequest(ComposePartsRequest):
    """合成画像のステッカーPDF出力リクエストモデル。"""

    paper_size: str = "A4"
    paper_width_mm: Optional[float] = None
    paper_height_mm: Optional[float] = None
    auto_fill: bool = True
    copy_count: int = 1
    gap_mm: float = 3.0
    show_crop_marks: bool = True


class ComposeExportSvgRequest(ComposePartsRequest):
    """合成画像のインレタSVG出力リクエストモデル。"""

    mirror: bool = False
    exclude_black: bool = False
    include_type_colors: bool = True


def _store_preview_session(session_id: str, payload: dict) -> None:
    """古いセッションをFIFOで破棄しつつプレビュー中間画像をキャッシュする。"""
    with PREVIEW_LOCK:
        if session_id in PREVIEW_CACHE:
            PREVIEW_CACHE.move_to_end(session_id)
        PREVIEW_CACHE[session_id] = payload
        while len(PREVIEW_CACHE) > MAX_PREVIEW_CACHE:
            PREVIEW_CACHE.popitem(last=False)


def _get_preview_session(session_id: str) -> dict | None:
    """キャッシュ済みセッションをスレッドセーフに取得し、LRU順位を更新する。"""
    with PREVIEW_LOCK:
        session = PREVIEW_CACHE.get(session_id)
        if session is not None:
            PREVIEW_CACHE.move_to_end(session_id)
        return session


def _validate_image_extension(filename: str | None) -> None:
    """アップロードまたは選択されたファイル名の拡張子がPNG/JPGか確認する。"""
    if not filename:
        raise ValueError("ファイル名が空です。PNGまたはJPGファイルを選択してください。")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"未対応のファイル形式（{ext or '拡張子なし'}）です。PNGまたはJPGファイルを指定してください。"
        )


@app.get("/")
async def index() -> FileResponse:
    """単一HTMLフロントエンドを返す。"""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(
            status_code=500,
            detail="フロントエンドファイル（static/index.html）が見つかりません。",
        )
    return FileResponse(index_path)


@app.get("/api/local-images")
async def list_local_images() -> JSONResponse:
    """
    プロジェクトルート直下に配置されたローカル画像ファイル（PNG / JPG）の一覧を返す。
    """
    files = sorted(
        [
            p.name
            for p in BASE_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
        ]
    )
    return JSONResponse({"images": files})


@app.get("/api/local-images/{filename}")
async def get_local_image(filename: str) -> FileResponse:
    """
    プロジェクトルート直下の指定画像ファイルを返す（ディレクトリトラバーサル防止付き）。
    """
    # ファイル名部分のみを取り出してルート外へのアクセスを防ぐ
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="不正なファイル名が指定されました。")

    target_path = (BASE_DIR / safe_name).resolve()
    if target_path.parent != BASE_DIR.resolve() or not target_path.is_file():
        raise HTTPException(status_code=404, detail="指定された画像ファイルが見つかりません。")
    if target_path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="PNGまたはJPG画像のみ読み込めます。")

    return FileResponse(target_path)


def _process_perspective(
    filename: str | None,
    raw_bytes: bytes,
    points: str,
    width_mm: float,
    height_mm: float,
    dpi: int,
    preview: bool,
) -> dict:
    """台形補正のCPU処理本体（ワーカースレッドプール上で実行）。"""
    _validate_image_extension(filename)
    image_bgr = decode_image_bytes(raw_bytes)

    # 4隅座標のJSON文字列をパース（[[x0,y0], [x1,y1], [x2,y2], [x3,y3]]）
    try:
        parsed_points = json.loads(points)
    except json.JSONDecodeError as exc:
        raise ValueError("4隅座標のJSON形式が不正です。") from exc

    if not isinstance(parsed_points, list):
        raise ValueError("4隅座標は4点の配列として送信してください。")

    result = warp_perspective_image(
        image_bgr=image_bgr,
        points=parsed_points,
        width_mm=width_mm,
        height_mm=height_mm,
        dpi=dpi,
        preview=preview,
    )
    warped_bgr = result["image_bgr"]
    image_data_url = encode_png_base64(warped_bgr)

    # Phase 2: スライダー操作やスポイト抽出を高速化するため、元色補正結果も同時に生成・キャッシュする
    normalized_bgr = normalize_illumination_and_contrast(warped_bgr)
    normalized_data_url = encode_png_base64(normalized_bgr)
    session_id = uuid.uuid4().hex
    _store_preview_session(
        session_id,
        {
            "source_raw_bytes": raw_bytes,
            "points": parsed_points,
            "width_mm": float(width_mm),
            "height_mm": float(height_mm),
            "dpi": int(dpi),
            "warped_bgr": warped_bgr,
            "normalized_bgr": normalized_bgr,
            "normalized_data_url": normalized_data_url,
            "pre_brush_cache": {},
            "pre_brush_lock": threading.Lock(),
            "output_width_px": result["output_width_px"],
            "output_height_px": result["output_height_px"],
        },
    )

    clamped_message = ""
    if result["clamped"]:
        clamped_message = (
            f"出力サイズ上限（長辺 {MAX_OUTPUT_LONG_EDGE} px）を超えたため、"
            f"アスペクト比を維持して {result['target_width_px']} × {result['target_height_px']} px に調整しました。"
        )

    return {
        "session_id": session_id,
        "image_data_url": image_data_url,
        "normalized_data_url": normalized_data_url,
        "source_width_px": result["source_width_px"],
        "source_height_px": result["source_height_px"],
        "target_width_px": result["target_width_px"],
        "target_height_px": result["target_height_px"],
        "output_width_px": result["output_width_px"],
        "output_height_px": result["output_height_px"],
        "clamped": result["clamped"],
        "clamped_message": clamped_message,
        "resolution_warning": result["resolution_warning"],
    }


@app.post("/api/perspective")
async def api_perspective(
    file: UploadFile = File(...),
    points: str = Form(...),
    width_mm: float = Form(...),
    height_mm: float = Form(...),
    dpi: int = Form(DEFAULT_DPI),
    preview: bool = Form(True),
) -> JSONResponse:
    """
    アップロードされた画像と元画像実ピクセル座標の4隅を受け取り、台形補正結果を返す。
    不正入力時はサーバーを落とさず日本語エラーメッセージ（HTTP 400）を返す。
    """
    try:
        _validate_image_extension(file.filename)
        raw_bytes = await file.read()
        payload = await run_in_threadpool(
            _process_perspective,
            file.filename,
            raw_bytes,
            points,
            width_mm,
            height_mm,
            dpi,
            preview,
        )
        return JSONResponse(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"台形補正のサーバー処理中に予期しないエラーが発生しました: {exc}",
        ) from exc


@app.post("/api/cleanse")
def api_cleanse(req: CleanseRequest) -> JSONResponse:
    """
    キャッシュされた台形補正画像に対し、照明ムラ補正・色分離・リカラーをリアルタイム実行する。
    """
    session = _get_preview_session(req.session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail="プレビューセッションが見つかりません。もう一度「補正」ボタンを押してください。",
        )

    try:
        type_colors_payload = (
            [spec.model_dump() for spec in req.type_colors]
            if req.type_colors is not None
            else None
        )
        region_overrides_payload = (
            [ov.model_dump() for ov in req.region_overrides]
            if req.region_overrides is not None
            else None
        )
        brush_strokes_payload = (
            [br.model_dump() for br in req.brush_strokes]
            if req.brush_strokes is not None
            else None
        )

        # 保存済み単体パーツの編集セッション時は、再二値化・再分割せず直接レタッチ反映する
        if session.get("is_single_part"):
            type_hex_list = (
                [str(spec.target_hex) for spec in req.type_colors]
                if req.type_colors is not None
                else [req.type_hex]
            )
            edit_res = render_single_part_edit(
                part_bundle=session["part_bundle"],
                black_hex=req.black_hex,
                white_hex=req.white_hex,
                type_hexes=type_hex_list,
                region_overrides=region_overrides_payload,
                brush_strokes=brush_strokes_payload,
                preview=True,
                build_masks=False,
            )
            output_data_url = encode_png_base64(edit_res["image_bgr"], compression=1)
            return JSONResponse(
                {
                    "image_data_url": output_data_url,
                    "mode": "recolor",
                    "output_width_px": edit_res["output_width_px"],
                    "output_height_px": edit_res["output_height_px"],
                    "layer_ratios": edit_res["layer_ratios"],
                    "detected_split_x_ratio": None,
                }
            )

        with session["pre_brush_lock"]:
            cleanse_result = cleanse_image(
                image_bgr=session["warped_bgr"],
                mode=req.mode,
                bw_threshold=req.bw_threshold,
                color_distance_threshold=req.color_distance_threshold,
                denoise_strength=req.denoise_strength,
                black_hex=req.black_hex,
                white_hex=req.white_hex,
                type_hex=req.type_hex,
                picked_rgb=req.picked_rgb,
                normalized_bgr=session["normalized_bgr"],
                type_colors=type_colors_payload,
                unify_type_components=req.unify_type_components,
                edge_smooth=req.edge_smooth,
                region_overrides=region_overrides_payload,
                edge_trim_px=req.edge_trim_px,
                white_edge_adjust=req.white_edge_adjust,
                type1_edge_adjust=req.type1_edge_adjust,
                type2_edge_adjust=req.type2_edge_adjust,
                vector_smooth=req.vector_smooth,
                straight_split=req.straight_split,
                split_x_ratio=req.split_x_ratio,
                redraw_rounded_box=req.redraw_rounded_box,
                render_mode=req.render_mode,
                round_pen_k=req.round_pen_k,
                round_pen_close=req.round_pen_close,
                white_detect_mode=req.white_detect_mode,
                white_max_saturation=req.white_max_saturation,
                brush_strokes=brush_strokes_payload,
                supersample_long_edge=1200,
                build_masks=False,
                pre_brush_cache=session["pre_brush_cache"],
            )

        # 元色補正モード時は既にエンコード済みのData URLをそのまま返してエンコード負荷を減らす
        if req.mode == "original" and req.edge_trim_px == 0:
            output_data_url = session["normalized_data_url"]
        else:
            output_data_url = encode_png_base64(cleanse_result["image_bgr"], compression=1)

        return JSONResponse(
            {
                "image_data_url": output_data_url,
                "mode": req.mode,
                "output_width_px": session["output_width_px"],
                "output_height_px": session["output_height_px"],
                "layer_ratios": cleanse_result["layer_ratios"],
                "detected_split_x_ratio": cleanse_result.get("detected_split_x_ratio"),
            }
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"色クレンジング処理中に予期しないエラーが発生しました: {exc}",
        ) from exc


def _run_fullres_cleanse_from_session(req: CleanseRequest, force_recolor: bool = False) -> tuple[dict, dict]:
    """
    セッションに保存された元画像・4隅座標・実寸mm・DPIを用いて、
    最終出力用の高解像度台形補正（preview=False）と色クレンジングを実行する。
    """
    session = _get_preview_session(req.session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail="出力セッションが見つかりません。もう一度「補正」ボタンを押してから出力してください。",
        )

    region_overrides_payload = (
        [ov.model_dump() for ov in req.region_overrides]
        if req.region_overrides is not None
        else None
    )
    brush_strokes_payload = (
        [br.model_dump() for br in req.brush_strokes]
        if req.brush_strokes is not None
        else None
    )

    if session.get("is_single_part"):
        type_hex_list = (
            [str(spec.target_hex) for spec in req.type_colors]
            if req.type_colors is not None
            else [req.type_hex]
        )
        edit_res = render_single_part_edit(
            part_bundle=session["part_bundle"],
            black_hex=req.black_hex,
            white_hex=req.white_hex,
            type_hexes=type_hex_list,
            region_overrides=region_overrides_payload,
            brush_strokes=brush_strokes_payload,
            preview=False,
            build_masks=True,
        )
        return session, edit_res

    source_bgr = decode_image_bytes(session["source_raw_bytes"])
    warp_res = warp_perspective_image(
        image_bgr=source_bgr,
        points=session["points"],
        width_mm=session["width_mm"],
        height_mm=session["height_mm"],
        dpi=session["dpi"],
        preview=False,
        # Nゲージ(6.5×2.0mm等)の極小サイズでも文字の細部が潰れないよう最低1200pxを確保する
        min_long_edge=1200,
    )
    highres_bgr = warp_res["image_bgr"]

    type_colors_payload = (
        [spec.model_dump() for spec in req.type_colors]
        if req.type_colors is not None
        else None
    )
    cleanse_res = cleanse_image(
        image_bgr=highres_bgr,
        mode="recolor" if force_recolor else req.mode,
        bw_threshold=req.bw_threshold,
        color_distance_threshold=req.color_distance_threshold,
        denoise_strength=req.denoise_strength,
        black_hex=req.black_hex,
        white_hex=req.white_hex,
        type_hex=req.type_hex,
        picked_rgb=req.picked_rgb,
        type_colors=type_colors_payload,
        unify_type_components=req.unify_type_components,
        edge_smooth=req.edge_smooth,
        region_overrides=region_overrides_payload,
        edge_trim_px=req.edge_trim_px,
        white_edge_adjust=req.white_edge_adjust,
        type1_edge_adjust=req.type1_edge_adjust,
        type2_edge_adjust=req.type2_edge_adjust,
        vector_smooth=req.vector_smooth,
        straight_split=req.straight_split,
        split_x_ratio=req.split_x_ratio,
        redraw_rounded_box=req.redraw_rounded_box,
        render_mode=req.render_mode,
        round_pen_k=req.round_pen_k,
        round_pen_close=req.round_pen_close,
        white_detect_mode=req.white_detect_mode,
        white_max_saturation=req.white_max_saturation,
        brush_strokes=brush_strokes_payload,
    )
    return session, cleanse_res


@app.post("/api/export/pdf")
def api_export_pdf(req: ExportPdfRequest) -> Response:
    """
    高解像度補正・クレンジング済み画像を実寸(mm)で面付けした印刷用PDFを生成して返す。
    """
    try:
        session, cleanse_res = _run_fullres_cleanse_from_session(req, force_recolor=False)
        pdf_res = generate_sticker_pdf(
            image_bgr=cleanse_res["image_bgr"],
            item_width_mm=session["width_mm"],
            item_height_mm=session["height_mm"],
            paper_size=req.paper_size,
            paper_width_mm=req.paper_width_mm,
            paper_height_mm=req.paper_height_mm,
            auto_fill=req.auto_fill,
            copy_count=req.copy_count,
            gap_mm=req.gap_mm,
            show_crop_marks=req.show_crop_marks,
        )
        # 検証や再確認用にも output/ へ最新ファイルを保存する
        (OUTPUT_DIR / "direction_sign_stickers.pdf").write_bytes(pdf_res["pdf_bytes"])

        return Response(
            content=pdf_res["pdf_bytes"],
            media_type="application/pdf",
            headers={
                "Content-Disposition": 'attachment; filename="direction_sign_stickers.pdf"',
                "X-Items-Placed": str(pdf_res["items_placed"]),
                "X-Page-Count": str(pdf_res["page_count"]),
            },
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"PDF生成中に予期しないエラーが発生しました: {exc}",
        ) from exc


@app.post("/api/export/svg")
def api_export_svg(req: ExportSvgRequest) -> Response:
    """
    色別2値マスクを vtracer でベクター化し、レイヤー分け・反転・透過対応SVGを生成して返す。
    """
    try:
        session, cleanse_res = _run_fullres_cleanse_from_session(req, force_recolor=True)
        svg_res = generate_inreta_svg(
            mask_black=cleanse_res["mask_black"],
            mask_white=cleanse_res["mask_white"],
            type_masks=cleanse_res["type_masks"],
            width_mm=session["width_mm"],
            height_mm=session["height_mm"],
            black_hex=req.black_hex,
            white_hex=req.white_hex,
            mirror=req.mirror,
            exclude_black=req.exclude_black,
            include_type_colors=req.include_type_colors,
        )
        (OUTPUT_DIR / "direction_sign_inreta.svg").write_bytes(svg_res["svg_bytes"])

        return Response(
            content=svg_res["svg_bytes"],
            media_type="image/svg+xml; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="direction_sign_inreta.svg"',
                "X-Svg-Layers": ",".join(svg_res["layers"]),
            },
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"SVG生成中に予期しないエラーが発生しました: {exc}",
        ) from exc


@app.get("/api/parts")
async def api_list_parts() -> JSONResponse:
    """
    保存済みの種別（parts/types）および行先（parts/dests）パーツ一覧を返す。
    """
    try:
        return JSONResponse(list_parts(PARTS_DIR))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"パーツ一覧の取得中にエラーが発生しました: {exc}",
        ) from exc


@app.get("/api/parts/image/{kind}/{part_id}")
async def api_get_part_image(kind: str, part_id: str) -> FileResponse:
    """
    保存済みパーツのPNG画像を返す（サムネイル表示・確認用）。
    """
    try:
        png_path = get_part_image_path(PARTS_DIR, kind, part_id)
        return FileResponse(png_path, media_type="image/png")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/parts/load-for-edit")
def api_load_part_for_edit(req: LoadPartEditRequest) -> JSONResponse:
    """
    保存済みの種別または行先パーツをタブ2のレタッチ編集セッションとして読み込む。
    """
    try:
        bundle = _load_part_bundle(PARTS_DIR, req.kind, req.part_id)
        meta = bundle["meta"]
        black_hex = str(meta.get("black_hex") or DEFAULT_BLACK_HEX)
        white_hex = str(meta.get("white_hex") or DEFAULT_WHITE_HEX)
        type_hexes = [str(h) for h in (meta.get("type_hexes") or [])]

        init_res = render_single_part_edit(
            part_bundle=bundle,
            black_hex=black_hex,
            white_hex=white_hex,
            type_hexes=type_hexes,
            preview=True,
            build_masks=False,
        )
        preview_data_url = encode_png_base64(init_res["image_bgr"], compression=1)

        src_w_mm = float(meta.get("source_width_mm") or 80.0)
        src_h_mm = float(meta.get("source_height_mm") or 25.0)
        w_ratio = float(meta.get("width_ratio") or 0.5)
        part_w_mm = max(1.0, round(src_w_mm * w_ratio, 2))
        part_dpi = int(meta.get("dpi") or DEFAULT_DPI)

        session_id = uuid.uuid4().hex
        _store_preview_session(
            session_id,
            {
                "is_single_part": True,
                "part_kind": req.kind,
                "part_id": req.part_id,
                "part_bundle": bundle,
                "width_mm": part_w_mm,
                "height_mm": src_h_mm,
                "dpi": part_dpi,
                "output_width_px": init_res["output_width_px"],
                "output_height_px": init_res["output_height_px"],
                "normalized_data_url": preview_data_url,
                "pre_brush_cache": {},
                "pre_brush_lock": threading.Lock(),
            },
        )

        return JSONResponse(
            {
                "session_id": session_id,
                "image_data_url": preview_data_url,
                "normalized_data_url": preview_data_url,
                "output_width_px": init_res["output_width_px"],
                "output_height_px": init_res["output_height_px"],
                "source_width_px": init_res["source_width_px"],
                "source_height_px": init_res["source_height_px"],
                "layer_ratios": init_res["layer_ratios"],
                "part": meta,
            }
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"パーツの編集読み込み中に予期しないエラーが発生しました: {exc}",
        ) from exc


@app.post("/api/parts/save")
def api_save_part(req: SavePartRequest) -> JSONResponse:
    """
    現在の高解像度クレンジング結果を境界X位置で左右に分割し、
    種別（左側）または行先（右側）のパーツとしてローカルへ保存する。
    単体パーツ編集中セッションの場合は分割せずそのまま保存・上書きする。
    """
    try:
        session, cleanse_res = _run_fullres_cleanse_from_session(req, force_recolor=False)
        if session.get("is_single_part"):
            saved = save_edited_single_part(
                parts_root=PARTS_DIR,
                kind=req.kind,
                name=req.name,
                part_bgr=cleanse_res["full_bgr"],
                part_label=cleanse_res["label_map"],
                orig_meta=session["part_bundle"]["meta"],
                black_hex=req.black_hex,
                white_hex=req.white_hex,
                type_hexes=cleanse_res["type_hexes"],
                overwrite_part_id=req.overwrite_part_id,
                overwrite_same_name=req.overwrite_same_name,
            )
        else:
            saved = save_part_from_cleanse(
                parts_root=PARTS_DIR,
                kind=req.kind,
                name=req.name,
                cleanse_res=cleanse_res,
                width_mm=session["width_mm"],
                height_mm=session["height_mm"],
                dpi=session["dpi"],
                black_hex=req.black_hex,
                white_hex=req.white_hex,
                split_x_ratio=req.split_x_ratio,
                overwrite_part_id=req.overwrite_part_id,
                overwrite_same_name=req.overwrite_same_name,
            )
        return JSONResponse({"part": saved})
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"パーツ保存中に予期しないエラーが発生しました: {exc}",
        ) from exc


@app.delete("/api/parts/{kind}/{part_id}")
async def api_delete_part(kind: str, part_id: str) -> JSONResponse:
    """
    保存済みの種別・行先パーツを削除する。
    """
    try:
        delete_part(PARTS_DIR, kind, part_id)
        return JSONResponse({"deleted": True, "kind": kind, "id": part_id})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"パーツ削除中に予期しないエラーが発生しました: {exc}",
        ) from exc


@app.post("/api/parts/compose")
def api_compose_parts(req: ComposePartsRequest) -> JSONResponse:
    """
    保存済みの種別パーツと行先パーツを組み合わせて合成し、リアルタイムプレビュー画像を返す。
    """
    try:
        res = compose_parts(
            parts_root=PARTS_DIR,
            type_part_id=req.type_part_id,
            dest_part_id=req.dest_part_id,
            width_mm=req.width_mm,
            height_mm=req.height_mm,
            dpi=req.dpi,
            type_width_ratio=req.type_width_ratio,
            seam_offset_px=req.seam_offset_px,
            dest_fit_mode=req.dest_fit_mode,
            dest_offset_x=req.dest_offset_x,
            preview=True,
        )
        return JSONResponse(
            {
                "image_data_url": encode_png_base64(res["image_bgr"], compression=1),
                "output_width_px": res["output_width_px"],
                "output_height_px": res["output_height_px"],
                "composed_width_mm": res["composed_width_mm"],
                "composed_height_mm": res["composed_height_mm"],
                "type_width_ratio_used": res["type_width_ratio_used"],
                "dest_action": res["dest_action"],
                "layer_ratios": res["layer_ratios"],
                "type_name": res["type_name"],
                "dest_name": res["dest_name"],
            }
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"パーツ合成プレビュー生成中に予期しないエラーが発生しました: {exc}",
        ) from exc


@app.post("/api/parts/compose/export/pdf")
def api_compose_export_pdf(req: ComposeExportPdfRequest) -> Response:
    """
    合成した種別×行先の高解像度画像を実寸(mm)で面付けした印刷用PDFを生成して返す。
    """
    try:
        res = compose_parts(
            parts_root=PARTS_DIR,
            type_part_id=req.type_part_id,
            dest_part_id=req.dest_part_id,
            width_mm=req.width_mm,
            height_mm=req.height_mm,
            dpi=req.dpi,
            type_width_ratio=req.type_width_ratio,
            seam_offset_px=req.seam_offset_px,
            dest_fit_mode=req.dest_fit_mode,
            dest_offset_x=req.dest_offset_x,
            preview=False,
        )
        pdf_res = generate_sticker_pdf(
            image_bgr=res["image_bgr"],
            item_width_mm=res["composed_width_mm"],
            item_height_mm=res["composed_height_mm"],
            paper_size=req.paper_size,
            paper_width_mm=req.paper_width_mm,
            paper_height_mm=req.paper_height_mm,
            auto_fill=req.auto_fill,
            copy_count=req.copy_count,
            gap_mm=req.gap_mm,
            show_crop_marks=req.show_crop_marks,
        )
        (OUTPUT_DIR / "composed_direction_sign_stickers.pdf").write_bytes(pdf_res["pdf_bytes"])

        return Response(
            content=pdf_res["pdf_bytes"],
            media_type="application/pdf",
            headers={
                "Content-Disposition": 'attachment; filename="composed_direction_sign_stickers.pdf"',
                "X-Items-Placed": str(pdf_res["items_placed"]),
                "X-Page-Count": str(pdf_res["page_count"]),
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"合成PDF生成中に予期しないエラーが発生しました: {exc}",
        ) from exc


@app.post("/api/parts/compose/export/svg")
def api_compose_export_svg(req: ComposeExportSvgRequest) -> Response:
    """
    合成した種別×行先の高解像度色別マスクをベクター化し、インレタ用SVGを生成して返す。
    """
    try:
        res = compose_parts(
            parts_root=PARTS_DIR,
            type_part_id=req.type_part_id,
            dest_part_id=req.dest_part_id,
            width_mm=req.width_mm,
            height_mm=req.height_mm,
            dpi=req.dpi,
            type_width_ratio=req.type_width_ratio,
            seam_offset_px=req.seam_offset_px,
            dest_fit_mode=req.dest_fit_mode,
            dest_offset_x=req.dest_offset_x,
            preview=False,
        )
        svg_res = generate_inreta_svg(
            mask_black=res["mask_black"],
            mask_white=res["mask_white"],
            type_masks=res["type_masks"],
            width_mm=res["composed_width_mm"],
            height_mm=res["composed_height_mm"],
            black_hex=res["black_hex"],
            white_hex=res["white_hex"],
            mirror=req.mirror,
            exclude_black=req.exclude_black,
            include_type_colors=req.include_type_colors,
        )
        (OUTPUT_DIR / "composed_direction_sign_inreta.svg").write_bytes(svg_res["svg_bytes"])

        return Response(
            content=svg_res["svg_bytes"],
            media_type="image/svg+xml; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="composed_direction_sign_inreta.svg"',
                "X-Svg-Layers": ",".join(svg_res["layers"]),
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"合成SVG生成中に予期しないエラーが発生しました: {exc}",
        ) from exc
