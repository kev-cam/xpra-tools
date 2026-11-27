// SPDX-License-Identifier: GPL-2.0-or-later
// SPDX-FileCopyrightText: 2026 D. Kevin Cameron
//
// xpra-view: turning what a draw packet carries into rows of blue, green,
// red, alpha - the layout a 24 or 32 bit X image has on a little endian
// machine.  Everything here is given by the server and checked as such:
// sizes against the packet's own, the decoders' output against the sizes.

#include "xv.h"

#include <setjmp.h>
#include <stdio.h>
#include <string.h>

#include <jpeglib.h>
#include <png.h>
#include <zlib.h>

const char *const pictureCodings[] = {"rgb24", "rgb32", "png", "jpeg", nullptr};

static const int MAX_SIDE = 32767;

static std::string optionStr(const XwValue *options, const char *key)
{
    char buf[32];
    return xwStr(xwGet(options, key), buf, sizeof(buf));
}

// "rgb24" and "rgb32": rows of rowstride bytes, pixels laid out as the
// "rgb_format" option says (BGRX, RGBA, RGB...), the lot possibly
// compressed.
static bool decodeRgb(const char *coding, const uint8_t *data, size_t len, int w, int h,
                      int rowstride, const XwValue *options, Pixels &out, std::string &err)
{
    std::string format = optionStr(options, "rgb_format");
    if (format.empty())
        format = strcmp(coding, "rgb32") == 0 ? "RGBX" : "RGB";
    int bpp = (int)format.size();
    int at[4] = {-1, -1, -1, -1};           // where blue, green, red, alpha are
    for (int i = 0; i < bpp && i < 4; i++) {
        switch (format[i]) {
        case 'B': at[0] = i; break;
        case 'G': at[1] = i; break;
        case 'R': at[2] = i; break;
        case 'A': at[3] = i; break;
        case 'X': break;
        default: bpp = 0;
        }
    }
    if (bpp < 3 || bpp > 4 || at[0] < 0 || at[1] < 0 || at[2] < 0) {
        err = "pixel format " + format + " is not one this client reads";
        return false;
    }
    if (rowstride <= 0)
        rowstride = w * bpp;
    if (rowstride < w * bpp || rowstride > MAX_SIDE * 4) {
        err = "a row of " + std::to_string(rowstride) + " bytes for " + std::to_string(w) + " pixels";
        return false;
    }
    size_t need = (size_t)rowstride * (h - 1) + (size_t)w * bpp;

    std::vector<uint8_t> plain;
    if (xwInt(xwGet(options, "lz4"), 0) > 0) {
        long size = xwLz4Size(data, len);
        if (size < 0 || (size_t)size < need || (size_t)size > (size_t)rowstride * h + 4096) {
            err = "compressed pixels of the wrong size";
            return false;
        }
        plain.resize((size_t)size + 1);
        if (xwLz4Decompress(data, len, plain.data(), (size_t)size) != size) {
            err = "compressed pixels that cannot be read";
            return false;
        }
        data = plain.data();
        len = (size_t)size;
    } else if (xwInt(xwGet(options, "zlib"), 0) > 0) {
        // what servers older than lz4 send
        plain.resize((size_t)rowstride * h);
        uLongf size = plain.size();
        if (uncompress(plain.data(), &size, data, len) != Z_OK) {
            err = "compressed pixels that cannot be read";
            return false;
        }
        data = plain.data();
        len = size;
    }
    if (len < need) {
        err = std::to_string(len) + " bytes of pixels where " + std::to_string(need) + " are needed";
        return false;
    }

    out.w = w;
    out.h = h;
    out.bgra.resize((size_t)w * h * 4);
    bool direct = bpp == 4 && at[0] == 0 && at[1] == 1 && at[2] == 2;
    for (int y = 0; y < h; y++) {
        const uint8_t *src = data + (size_t)y * rowstride;
        uint8_t *dst = out.bgra.data() + (size_t)y * w * 4;
        if (direct && at[3] == 3) {
            memcpy(dst, src, (size_t)w * 4);
            continue;
        }
        for (int x = 0; x < w; x++, src += bpp, dst += 4) {
            dst[0] = src[at[0]];
            dst[1] = src[at[1]];
            dst[2] = src[at[2]];
            dst[3] = at[3] >= 0 ? src[at[3]] : 255;
        }
    }
    return true;
}

bool decodePng(const uint8_t *data, size_t len, Pixels &out, std::string &err)
{
    png_image image;
    memset(&image, 0, sizeof(image));
    image.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_memory(&image, data, len)) {
        err = std::string("png: ") + image.message;
        return false;
    }
    if (image.width == 0 || image.height == 0 || image.width > (png_uint_32)MAX_SIDE ||
        image.height > (png_uint_32)MAX_SIDE) {
        png_image_free(&image);
        err = "png: unreasonable size";
        return false;
    }
    image.format = PNG_FORMAT_BGRA;
    out.w = (int)image.width;
    out.h = (int)image.height;
    out.bgra.resize((size_t)out.w * out.h * 4);
    if (!png_image_finish_read(&image, nullptr, out.bgra.data(), out.w * 4, nullptr)) {
        err = std::string("png: ") + image.message;
        png_image_free(&image);
        return false;
    }
    return true;
}

namespace {
struct JpegError {
    struct jpeg_error_mgr mgr;
    jmp_buf jump;
    char message[JMSG_LENGTH_MAX];
};

void jpegFail(j_common_ptr cinfo)
{
    JpegError *e = (JpegError *)cinfo->err;
    (*cinfo->err->format_message)(cinfo, e->message);
    longjmp(e->jump, 1);
}

void jpegQuiet(j_common_ptr, int)
{
}
}

static bool decodeJpeg(const uint8_t *data, size_t len, Pixels &out, std::string &err)
{
    struct jpeg_decompress_struct cinfo;
    JpegError jerr;
    cinfo.err = jpeg_std_error(&jerr.mgr);
    jerr.mgr.error_exit = jpegFail;
    jerr.mgr.emit_message = jpegQuiet;
    if (setjmp(jerr.jump)) {
        jpeg_destroy_decompress(&cinfo);
        err = std::string("jpeg: ") + jerr.message;
        return false;
    }
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, (unsigned char *)data, (unsigned long)len);
    jpeg_read_header(&cinfo, TRUE);
    if (cinfo.image_width == 0 || cinfo.image_height == 0 || cinfo.image_width > (unsigned)MAX_SIDE ||
        cinfo.image_height > (unsigned)MAX_SIDE) {
        jpeg_destroy_decompress(&cinfo);
        err = "jpeg: unreasonable size";
        return false;
    }
    cinfo.out_color_space = JCS_EXT_BGRA;       // libjpeg-turbo: alpha comes out 255
    jpeg_start_decompress(&cinfo);
    out.w = (int)cinfo.output_width;
    out.h = (int)cinfo.output_height;
    out.bgra.resize((size_t)out.w * out.h * 4);
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW row = out.bgra.data() + (size_t)cinfo.output_scanline * out.w * 4;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
}

bool decodePicture(const char *coding, const uint8_t *data, size_t len, int w, int h, int rowstride,
                   const XwValue *options, Pixels &out, std::string &err)
{
    if (w <= 0 || h <= 0 || w > MAX_SIDE || h > MAX_SIDE) {
        err = "a picture of " + std::to_string(w) + " by " + std::to_string(h);
        return false;
    }
    bool ok;
    if (strcmp(coding, "rgb24") == 0 || strcmp(coding, "rgb32") == 0)
        ok = decodeRgb(coding, data, len, w, h, rowstride, options, out, err);
    else if (strcmp(coding, "png") == 0)
        ok = decodePng(data, len, out, err);
    else if (strcmp(coding, "jpeg") == 0)
        ok = decodeJpeg(data, len, out, err);
    else {
        err = std::string("encoding ") + coding + " was not asked for";
        return false;
    }
    if (ok && (out.w != w || out.h != h)) {
        err = std::string(coding) + ": " + std::to_string(out.w) + "x" + std::to_string(out.h) +
              " inside a packet for " + std::to_string(w) + "x" + std::to_string(h);
        return false;
    }
    return ok;
}
