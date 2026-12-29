/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include <QImage>
#include <QTransform>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace KdeVisualSearch
{

/// Converts an FFmpeg counterclockwise display-matrix rotation angle (as returned by
/// `av_display_rotation_get`) into a normalized clockwise rotation in {0, 90, 180, 270}
/// suitable for `QTransform().rotate(deg)`.
inline int normalizeRotationCwDegrees(double ccwDegrees) noexcept
{
    if (!std::isfinite(ccwDegrees)) {
        return 0;
    }
    int cw = static_cast<int>(std::lround(-ccwDegrees / 90.0)) * 90;
    cw %= 360;
    if (cw < 0) {
        cw += 360;
    }
    return cw;
}

/// Pure-C++ equivalent of FFmpeg's `av_display_rotation_get(const int32_t matrix[9])`
/// (16.16 fixed-point 3x3 display transformation matrix), returning counterclockwise
/// rotation in degrees in [-180, 180], or NaN for singular matrices.
inline double displayMatrixCcwDegrees(const int32_t matrix[9]) noexcept
{
    if (!matrix) {
        return 0.0;
    }
    constexpr double kInvFp = 1.0 / 65536.0;
    const double a = static_cast<double>(matrix[0]) * kInvFp;
    const double b = static_cast<double>(matrix[1]) * kInvFp;
    const double c = static_cast<double>(matrix[3]) * kInvFp;
    const double d = static_cast<double>(matrix[4]) * kInvFp;

    const double scale0 = std::hypot(a, c);
    const double scale1 = std::hypot(b, d);
    if (scale0 < 1e-9 || scale1 < 1e-9 || !std::isfinite(scale0) || !std::isfinite(scale1)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
    const double cwRad = std::atan2(b / scale1, a / scale0);
    return -cwRad * kRadToDeg;
}

/// Rotates a QImage clockwise by `cwDegrees` (0 / 90 / 180 / 270) using QTransform.
inline QImage rotateImageCw(const QImage &src, int cwDegrees)
{
    if (src.isNull()) {
        return src;
    }
    const int deg = ((cwDegrees % 360) + 360) % 360;
    if (deg == 0) {
        return src;
    }
    QTransform xform;
    xform.rotate(static_cast<qreal>(deg));
    return src.transformed(xform, Qt::FastTransformation);
}

/// Rotates a packed 224x224 RGB24 frame buffer in-place clockwise by 0/90/180/270 degrees.
inline void rotateRgb224InPlace(std::vector<uint8_t> &rgb224, int cwDegrees)
{
    constexpr int kDim = 224;
    constexpr std::size_t kStride = kDim * 3;
    const int deg = ((cwDegrees % 360) + 360) % 360;
    if (deg == 0 || rgb224.size() != kStride * kDim) {
        return;
    }
    const QImage src(rgb224.data(), kDim, kDim, static_cast<int>(kStride), QImage::Format_RGB888);
    QImage rotated = rotateImageCw(src, deg);
    if (rotated.format() != QImage::Format_RGB888) {
        rotated = rotated.convertToFormat(QImage::Format_RGB888);
    }
    if (rotated.width() == kDim && rotated.height() == kDim) {
        for (int y = 0; y < kDim; ++y) {
            std::memcpy(rgb224.data() + static_cast<std::size_t>(y) * kStride,
                        rotated.constScanLine(y),
                        kStride);
        }
    }
}

} // namespace KdeVisualSearch
