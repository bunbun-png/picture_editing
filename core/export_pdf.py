# -*- coding: utf-8 -*-
"""
実寸(mm)面付け・トンボ付きステッカーPDF生成モジュール（Phase 3）。

reportlab を用いて指定された実寸（ミリメートル）および用紙サイズに基づき、
方向幕画像を正確な物理寸法で面付けし、必要に応じて各コマの外側にカット用トンボを描画する。
"""

from __future__ import annotations

import io
import math
from typing import Any

import cv2
import numpy as np
from PIL import Image
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

# 用紙サイズプリセット（幅mm, 高さmm）
PAPER_PRESETS_MM: dict[str, tuple[float, float]] = {
    "A4": (210.0, 297.0),
    "hagaki": (100.0, 148.0),
}


def resolve_paper_dimensions_mm(
    paper_size: str,
    paper_width_mm: float | None = None,
    paper_height_mm: float | None = None,
) -> tuple[float, float]:
    """
    用紙サイズ指定から (用紙幅mm, 用紙高さmm) を決定する。

    Args:
        paper_size: "A4", "hagaki", または "custom"。
        paper_width_mm: "custom" 時の用紙幅(mm)。
        paper_height_mm: "custom" 時の用紙高さ(mm)。

    Returns:
        (用紙幅mm, 用紙高さmm)
    """
    key = (paper_size or "").strip()
    if key in PAPER_PRESETS_MM:
        return PAPER_PRESETS_MM[key]

    if key == "custom":
        if (
            paper_width_mm is None
            or paper_height_mm is None
            or not math.isfinite(paper_width_mm)
            or not math.isfinite(paper_height_mm)
            or paper_width_mm <= 0
            or paper_height_mm <= 0
        ):
            raise ValueError("任意用紙サイズの幅(mm)と高さ(mm)は0より大きい値を指定してください。")
        return float(paper_width_mm), float(paper_height_mm)

    raise ValueError("用紙サイズは A4 / hagaki / custom のいずれかを指定してください。")


def _draw_crop_marks(
    pdf_canvas: canvas.Canvas,
    x_mm: float,
    y_mm: float,
    w_mm: float,
    h_mm: float,
    offset_mm: float,
    mark_len_mm: float,
) -> None:
    """
    1コマの4隅の厳密に外側にカット用ガイド線（トンボ：計8本）を描画する。
    x_mm, y_mm は reportlab 座標系（左下原点）でのコマ左下座標(mm)。
    """
    pdf_canvas.saveState()
    pdf_canvas.setStrokeColorRGB(0.0, 0.0, 0.0)
    # 印刷時にも視認しやすく実寸に影響しない極細線幅 (0.1mm)
    pdf_canvas.setLineWidth(0.1 * mm)

    x_left = x_mm
    x_right = x_mm + w_mm
    y_bottom = y_mm
    y_top = y_mm + h_mm

    # 左下コーナー
    pdf_canvas.line(
        (x_left - offset_mm - mark_len_mm) * mm,
        y_bottom * mm,
        (x_left - offset_mm) * mm,
        y_bottom * mm,
    )
    pdf_canvas.line(
        x_left * mm,
        (y_bottom - offset_mm - mark_len_mm) * mm,
        x_left * mm,
        (y_bottom - offset_mm) * mm,
    )

    # 右下コーナー
    pdf_canvas.line(
        (x_right + offset_mm) * mm,
        y_bottom * mm,
        (x_right + offset_mm + mark_len_mm) * mm,
        y_bottom * mm,
    )
    pdf_canvas.line(
        x_right * mm,
        (y_bottom - offset_mm - mark_len_mm) * mm,
        x_right * mm,
        (y_bottom - offset_mm) * mm,
    )

    # 左上コーナー
    pdf_canvas.line(
        (x_left - offset_mm - mark_len_mm) * mm,
        y_top * mm,
        (x_left - offset_mm) * mm,
        y_top * mm,
    )
    pdf_canvas.line(
        x_left * mm,
        (y_top + offset_mm) * mm,
        x_left * mm,
        (y_top + offset_mm + mark_len_mm) * mm,
    )

    # 右上コーナー
    pdf_canvas.line(
        (x_right + offset_mm) * mm,
        y_top * mm,
        (x_right + offset_mm + mark_len_mm) * mm,
        y_top * mm,
    )
    pdf_canvas.line(
        x_right * mm,
        (y_top + offset_mm) * mm,
        x_right * mm,
        (y_top + offset_mm + mark_len_mm) * mm,
    )

    pdf_canvas.restoreState()


def generate_sticker_pdf(
    image_bgr: np.ndarray,
    item_width_mm: float,
    item_height_mm: float,
    paper_size: str = "A4",
    paper_width_mm: float | None = None,
    paper_height_mm: float | None = None,
    auto_fill: bool = True,
    copy_count: int = 1,
    gap_mm: float = 3.0,
    margin_mm: float = 10.0,
    show_crop_marks: bool = True,
) -> dict[str, Any]:
    """
    高解像度クレンジング済み画像を実寸(mm)で面付けした印刷用PDFを生成する。

    Args:
        image_bgr: 埋め込むOpenCV BGR画像。
        item_width_mm: 1コマの幅(mm)。
        item_height_mm: 1コマの高さ(mm)。
        paper_size: 用紙サイズ（"A4", "hagaki", "custom"）。
        paper_width_mm: "custom" 時の用紙幅(mm)。
        paper_height_mm: "custom" 時の用紙高さ(mm)。
        auto_fill: True の場合、1ページに収まる最大個数を自動敷き詰めする。
        copy_count: auto_fill=False 時の複製個数（1ページを超えると複数ページへ自動分割）。
        gap_mm: コマ間の余白(mm)。
        margin_mm: 用紙外周余白(mm)。
        show_crop_marks: 各コマ外側のトンボ描画ON/OFF。

    Returns:
        pdf_bytes, page_count, items_placed, cols, rows, paper_width_mm, paper_height_mm, placements。
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("PDFに埋め込む画像が空です。")
    if not math.isfinite(item_width_mm) or not math.isfinite(item_height_mm) or item_width_mm <= 0 or item_height_mm <= 0:
        raise ValueError("1コマの実寸（幅・高さmm）は0より大きい値を指定してください。")
    if not math.isfinite(gap_mm) or gap_mm < 0:
        raise ValueError("コマ間の余白(mm)は0以上の値を指定してください。")
    if not math.isfinite(margin_mm) or margin_mm < 0:
        raise ValueError("用紙余白(mm)は0以上の値を指定してください。")
    if not auto_fill and (copy_count < 1 or copy_count > 5000):
        raise ValueError("複製個数は1〜5000の整数で指定してください。")

    pw_mm, ph_mm = resolve_paper_dimensions_mm(paper_size, paper_width_mm, paper_height_mm)

    avail_w = pw_mm - 2.0 * margin_mm
    avail_h = ph_mm - 2.0 * margin_mm
    if avail_w < item_width_mm or avail_h < item_height_mm:
        raise ValueError(
            f"1コマのサイズ（{item_width_mm:g} × {item_height_mm:g} mm）が"
            f"用紙の印刷可能領域（{avail_w:g} × {avail_h:g} mm）を超えています。"
        )

    cols = int(math.floor((avail_w + gap_mm + 1e-9) / (item_width_mm + gap_mm)))
    rows = int(math.floor((avail_h + gap_mm + 1e-9) / (item_height_mm + gap_mm)))
    cols = max(1, cols)
    rows = max(1, rows)
    per_page = cols * rows

    total_items = per_page if auto_fill else int(copy_count)
    page_count = int(math.ceil(total_items / float(per_page)))

    # 埋め込み画像を lossless PNG 経由で ImageReader に変換（色再現と鮮明さを維持）
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)
    img_buf = io.BytesIO()
    pil_img.save(img_buf, format="PNG")
    img_buf.seek(0)
    img_reader = ImageReader(img_buf)

    # トンボ用の外側オフセットと線長（コマ間余白や外周余白に収まる安全な長さ）
    if gap_mm > 0:
        offset_mm = min(1.0, max(0.25, gap_mm * 0.25))
    else:
        offset_mm = 0.5
    max_mark = max(0.8, min(margin_mm - offset_mm - 0.3, 2.5))
    mark_len_mm = min(2.5, max_mark)

    pdf_buf = io.BytesIO()
    c = canvas.Canvas(pdf_buf, pagesize=(pw_mm * mm, ph_mm * mm))
    c.setTitle("方向幕ステッカー")

    placements: list[dict[str, Any]] = []
    placed = 0
    for page_idx in range(page_count):
        if page_idx > 0:
            c.showPage()
        for r_idx in range(rows):
            for c_idx in range(cols):
                if placed >= total_items:
                    break
                x_mm = margin_mm + c_idx * (item_width_mm + gap_mm)
                # 上から順に配置するため、reportlab の左下原点に合わせてY座標を算出
                y_mm = ph_mm - margin_mm - (r_idx + 1) * item_height_mm - r_idx * gap_mm

                c.drawImage(
                    img_reader,
                    x_mm * mm,
                    y_mm * mm,
                    width=item_width_mm * mm,
                    height=item_height_mm * mm,
                    preserveAspectRatio=False,
                    mask=None,
                )
                if show_crop_marks:
                    _draw_crop_marks(
                        c,
                        x_mm=x_mm,
                        y_mm=y_mm,
                        w_mm=item_width_mm,
                        h_mm=item_height_mm,
                        offset_mm=offset_mm,
                        mark_len_mm=mark_len_mm,
                    )

                placements.append(
                    {
                        "page": page_idx + 1,
                        "row": r_idx + 1,
                        "col": c_idx + 1,
                        "x_mm": round(x_mm, 4),
                        "y_mm": round(y_mm, 4),
                        "width_mm": round(item_width_mm, 4),
                        "height_mm": round(item_height_mm, 4),
                        "crop_offset_mm": round(offset_mm, 4) if show_crop_marks else None,
                        "crop_length_mm": round(mark_len_mm, 4) if show_crop_marks else None,
                    }
                )
                placed += 1
            if placed >= total_items:
                break

    c.save()
    pdf_bytes = pdf_buf.getvalue()

    return {
        "pdf_bytes": pdf_bytes,
        "page_count": page_count,
        "items_placed": placed,
        "cols": cols,
        "rows": rows,
        "paper_width_mm": pw_mm,
        "paper_height_mm": ph_mm,
        "placements": placements,
    }
