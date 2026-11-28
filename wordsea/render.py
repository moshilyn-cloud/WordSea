"""Measure and composite SimHei glyph masks using Windows GDI and PNG."""

import ctypes
from ctypes import wintypes as win
from dataclasses import dataclass
import os
import struct
import zlib

from .layout import AXIS_DOT_WIDTH


TEXT_HALO_GRAY = 230


@dataclass(frozen=True)
class Glyph:
    width: int
    height: int
    pixels: bytes

    @property
    def size(self):
        return self.width, self.height


class _BitmapHeader(ctypes.Structure):
    _fields_ = [("size", win.DWORD), ("width", win.LONG), ("height", win.LONG),
                ("planes", win.WORD), ("bits", win.WORD), ("compression", win.DWORD),
                ("image_size", win.DWORD), ("xppm", win.LONG), ("yppm", win.LONG),
                ("used", win.DWORD), ("important", win.DWORD)]


def _bind(library, name, result, *arguments):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = arguments
    return function


class SimHei:
    """Rasterize once. The exact cropped ink bitmap defines the measured box."""

    face = "SimHei"

    def __enter__(self):
        if os.name != "nt":
            raise OSError("黑体渲染需要 Windows GDI")
        gdi = ctypes.WinDLL("gdi32", use_last_error=True)
        handle, pointer, integer = win.HANDLE, ctypes.c_void_p, ctypes.c_int
        create_dc = _bind(gdi, "CreateCompatibleDC", handle, handle)
        self.delete_dc = _bind(gdi, "DeleteDC", win.BOOL, handle)
        self.delete = _bind(gdi, "DeleteObject", win.BOOL, handle)
        self.select = _bind(gdi, "SelectObject", handle, handle, handle)
        self.create_font = _bind(gdi, "CreateFontW", handle, *([integer] * 5), *([win.DWORD] * 8), win.LPCWSTR)
        self.font_face = _bind(gdi, "GetTextFaceW", integer, handle, integer, win.LPWSTR)
        self.glyph_indices = _bind(gdi, "GetGlyphIndicesW", win.DWORD, handle, win.LPCWSTR,
                                   integer, ctypes.POINTER(win.WORD), win.DWORD)
        self.text_extent = _bind(gdi, "GetTextExtentPoint32W", win.BOOL, handle, win.LPCWSTR,
                                 integer, ctypes.POINTER(win.SIZE))
        self.create_dib = _bind(gdi, "CreateDIBSection", handle, handle, ctypes.POINTER(_BitmapHeader),
                                win.UINT, ctypes.POINTER(pointer), handle, win.DWORD)
        self.text_out = _bind(gdi, "TextOutW", win.BOOL, handle, integer, integer, win.LPCWSTR, integer)
        self.flush = _bind(gdi, "GdiFlush", win.BOOL)
        set_text = _bind(gdi, "SetTextColor", win.DWORD, handle, win.DWORD)
        set_mode = _bind(gdi, "SetBkMode", integer, handle, integer)
        self.dc = create_dc(None)
        if not self.dc:
            raise OSError("无法创建 Windows 字体设备")
        set_mode(self.dc, 1)  # transparent background on a cleared DIB
        set_text(self.dc, 0xFFFFFF)
        self.fonts = {}
        return self

    def __exit__(self, *_):
        self.delete_dc(self.dc)
        for font in self.fonts.values():
            self.delete(font)

    def glyph(self, text, size):
        if size not in self.fonts:
            font = self.create_font(-size, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 4, 0, self.face)
            if not font:
                raise OSError(f"无法载入黑体 {size} px")
            self.fonts[size] = font
        previous_font = self.select(self.dc, self.fonts[size])
        try:
            family = ctypes.create_unicode_buffer(64)
            self.font_face(self.dc, len(family), family)
            if family.value.lower() not in {"simhei", "黑体"}:
                raise OSError(f"找不到黑体 SimHei，系统返回的字体为 {family.value!r}")
            units = len(text.encode("utf-16-le")) // 2
            indices = (win.WORD * units)()
            if (self.glyph_indices(self.dc, text, units, indices, 1) == 0xFFFFFFFF
                    or 0xFFFF in indices):
                raise ValueError(f"黑体缺少文字 {text!r} 所需的字形")
            extent = win.SIZE()
            if not self.text_extent(self.dc, text, units, ctypes.byref(extent)):
                raise OSError(f"无法测量文字 {text!r}")
            return self._raster(text, units, extent, size)
        finally:
            self.select(self.dc, previous_font)

    def _raster(self, text, units, extent, margin):
        width, height = extent.cx + 2 * margin, extent.cy + 2 * margin
        header = _BitmapHeader(ctypes.sizeof(_BitmapHeader), width, -height, 1, 32)
        bits = ctypes.c_void_p()
        bitmap = self.create_dib(self.dc, ctypes.byref(header), 0, ctypes.byref(bits), None, 0)
        if not bitmap:
            raise OSError(f"无法创建文字 {text!r} 的位图")
        previous = self.select(self.dc, bitmap)
        try:
            byte_count = 4 * width * height
            ctypes.memset(bits, 0, byte_count)
            if not self.text_out(self.dc, margin, margin, text, units) or not self.flush():
                raise OSError(f"无法绘制文字 {text!r}")
            raw = ctypes.string_at(bits, byte_count)
        finally:
            self.select(self.dc, previous)
            self.delete(bitmap)
        mask = bytes((blue + green + red + 1) // 3
                     for blue, green, red in zip(raw[0::4], raw[1::4], raw[2::4]))
        rows = [(y, mask[y * width:(y + 1) * width]) for y in range(height)]
        ink_rows = [(y, row) for y, row in rows if row.strip(b"\0")]
        if not ink_rows:
            raise ValueError(f"文字 {text!r} 未产生可见字形")
        left = min(len(row) - len(row.lstrip(b"\0")) for _, row in ink_rows)
        right = max(len(row.rstrip(b"\0")) for _, row in ink_rows)
        top, bottom = ink_rows[0][0], ink_rows[-1][0] + 1
        if left == 0 or right == width or top == 0 or bottom == height:
            raise ValueError(f"文字 {text!r} 超出了字形位图")
        return Glyph(right - left, bottom - top, b"".join(row[left:right] for _, row in rows[top:bottom]))


def _composite(canvas, width, height, glyph, left, top, rgb, opacity):
    if left < 0 or top < 0 or left + glyph.width > width or top + glyph.height > height:
        raise ValueError("文字框超出画布")
    alpha = [round(value * opacity) for value in range(256)]
    for y in range(glyph.height):
        for x in range(glyph.width):
            strength = alpha[glyph.pixels[y * glyph.width + x]]
            if strength:
                offset = ((top + y) * width + left + x) * 3
                for channel, color in enumerate(rgb):
                    index = offset + channel
                    canvas[index] = (color * strength + canvas[index] * (255 - strength) + 127) // 255


def _chunk(kind, data):
    return (struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data)))


def _png(canvas, width, height):
    stride = width * 3
    pixels = b"".join(b"\0" + canvas[y * stride:(y + 1) * stride] for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(pixels))
            + _chunk(b"IEND", b""))


def _draw_axis(canvas, width, height, axis, glyphs):
    rgb = (105, 105, 105)
    pixel = bytes(rgb)
    for y in range(height):
        start = (y * width + axis.x) * 3
        canvas[start:start + 3] = pixel
    radius = AXIS_DOT_WIDTH // 2
    for level in axis.levels:
        for y in range(max(0, level - radius), min(height, level + radius + 1)):
            for dx in range(AXIS_DOT_WIDTH):
                if (dx - (radius - 1)) ** 2 + (y - level) ** 2 <= radius ** 2:
                    start = (y * width + axis.x + dx) * 3
                    canvas[start:start + 3] = pixel
    for glyph, (left, top), level in zip(glyphs, axis.labels, axis.levels, strict=True):
        middle = top + glyph.height // 2
        if axis.connect_labels and level != middle:
            start_x = axis.x + AXIS_DOT_WIDTH - 1
            dx, dy = left - 1 - start_x, middle - level
            steps = max(dx, abs(dy))
            for step in range(steps + 1):
                x = start_x + round(dx * step / steps)
                y = level + round(dy * step / steps)
                offset = 3 * (y * width + x)
                canvas[offset:offset + 3] = pixel
        _composite(canvas, width, height, glyph, left, top, rgb, 1.0)


def _protect_foreground(canvas, width, height, foreground, boxes, glyphs, opacity):
    # The blank border clips the one-pixel dilation at the four canvas edges.
    stride = width + 2
    mask = bytearray(stride * (height + 2))
    for record_id in foreground:
        box, glyph = boxes[record_id], glyphs[record_id]
        for y in range(glyph.height):
            start = (box.top + y + 1) * stride + box.left + 1
            row = glyph.pixels[y * glyph.width:(y + 1) * glyph.width]
            mask[start:start + glyph.width] = bytes(map(max, mask[start:start + glyph.width], row))
    for y in range(height):
        start = (y + 1) * stride + 1
        rows = [mask[start + delta:start + delta + width] for delta in (0, -1, 1, -stride, stride)]
        for x, coverage in enumerate(map(max, *rows)):
            alpha = round(coverage * opacity)
            if alpha:
                offset = 3 * (y * width + x)
                for channel in range(offset, offset + 3):
                    canvas[channel] += ((TEXT_HALO_GRAY - canvas[channel]) * alpha + 127) // 255


def render_png(layout, glyphs, colors, opacity, axis_glyphs=(), *, node_opacity=0.15, text_halo=False):
    width, height = layout.width, layout.height
    if glyphs.keys() != layout.boxes.keys() or colors.keys() != layout.boxes.keys():
        raise ValueError("渲染需要为每个布局 ID 提供一个字形和原色")
    for record_id, box in layout.boxes.items():
        if glyphs[record_id].size != (box.width, box.height):
            raise ValueError(f"{record_id} 的字形尺寸与布局不符")
        if box.left < 0 or box.top < 0 or box.right > width or box.bottom > height:
            raise ValueError("文字框超出画布")
    canvas = bytearray(b"\xff") * (width * height * 3)
    foreground = sorted(i for i in layout.boxes if i.startswith("m"))
    background = sorted(i for i in layout.boxes if not i.startswith("m"))

    def draw(layer):
        for record_id in layer:
            box = layout.boxes[record_id]
            color = bytes.fromhex(colors[record_id][1:])
            layer_opacity = node_opacity if record_id.startswith("n") else opacity
            _composite(canvas, width, height, glyphs[record_id], box.left, box.top, color, layer_opacity)
    draw(background)
    if text_halo and opacity > 0 and foreground:
        _protect_foreground(canvas, width, height, foreground, layout.boxes, glyphs, opacity)
    draw(foreground)
    if layout.axis is not None:
        _draw_axis(canvas, width, height, layout.axis, axis_glyphs)
    return _png(canvas, width, height)
