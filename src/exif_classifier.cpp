/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "exif_classifier.h"

#include <QDir>
#include <QFileInfo>

#include <mutex>

#ifdef HAVE_EXIV2
#include <exiv2/exiv2.hpp>
#endif

namespace KdeVisualSearch
{

namespace
{
bool isScreenshotSoftware(const QString &s)
{
    const QString lower = s.trimmed().toLower();
    return lower.contains(QLatin1String("spectacle"))
        || lower.contains(QLatin1String("flameshot"))
        || lower.contains(QLatin1String("gnome-screenshot"))
        || lower.contains(QLatin1String("ksnip"))
        || lower.contains(QLatin1String("greenshot"))
        || lower.contains(QLatin1String("shutter"))
        || lower == QLatin1String("grim")
        || lower.startsWith(QLatin1String("grim "))
        || lower == QLatin1String("scrot")
        || lower.contains(QLatin1String("snipping"))
        || lower.contains(QLatin1String("screenshot"));
}

bool isScreenshotFileName(const QString &fileNameLower)
{
    return fileNameLower.startsWith(QLatin1String("screenshot"))
        || fileNameLower.startsWith(QLatin1String("screen shot"))
        || fileNameLower.startsWith(QLatin1String("screen capture"))
        || fileNameLower.startsWith(QStringLiteral("снимок экрана"))
        || fileNameLower.startsWith(QStringLiteral("скриншот"))
        || fileNameLower.startsWith(QLatin1String("bildschirmfoto"))
        || fileNameLower.startsWith(QLatin1String("bildschirmaufnahme"))
        || fileNameLower.startsWith(QStringLiteral("capture d'écran"))
        || fileNameLower.startsWith(QStringLiteral("capture d’écran"))
        || fileNameLower.startsWith(QLatin1String("capture d'ecran"))
        || fileNameLower.startsWith(QLatin1String("zrzut ekranu"))
        || fileNameLower.startsWith(QLatin1String("captura de pantalla"))
        || fileNameLower.startsWith(QLatin1String("captura de tela"))
        || fileNameLower.startsWith(QStringLiteral("captura de ecrã"))
        || fileNameLower.startsWith(QLatin1String("schermata"))
        || fileNameLower.startsWith(QStringLiteral("スクリーンショット"))
        || fileNameLower.startsWith(QStringLiteral("截屏"))
        || fileNameLower.startsWith(QStringLiteral("截图"))
        || fileNameLower.startsWith(QStringLiteral("스크린샷"));
}

bool isScreenshotParentDir(const QFileInfo &fi)
{
    const QString parentLower = fi.dir().dirName().toLower();
    return parentLower == QLatin1String("screenshots")
        || parentLower.startsWith(QLatin1String("screenshots_"))
        || parentLower.startsWith(QLatin1String("screenshots-"))
        || parentLower == QStringLiteral("снимки экрана")
        || parentLower == QStringLiteral("скриншоты")
        || parentLower == QLatin1String("bildschirmfotos")
        || parentLower == QLatin1String("capturas de pantalla")
        || parentLower == QLatin1String("zrzuty ekranu");
}
} // namespace

std::optional<PhotoKind> classifyImageByMetadata(const QString &filePath) noexcept
{
    try {
        const QFileInfo fi(filePath);
        const QString fnameLower = fi.fileName().toLower();
        if (isScreenshotFileName(fnameLower) || isScreenshotParentDir(fi)) {
            return PhotoKind::Screenshot;
        }

#ifdef HAVE_EXIV2
        static std::once_flag s_exivLogOnce;
        std::call_once(s_exivLogOnce, []() {
            Exiv2::LogMsg::setLevel(Exiv2::LogMsg::mute);
        });

        auto image = Exiv2::ImageFactory::open(filePath.toStdString());
        if (!image) {
            return std::nullopt;
        }
        image->readMetadata();

        const Exiv2::ExifData &exif = image->exifData();
        if (!exif.empty()) {
            if (auto it = exif.findKey(Exiv2::ExifKey("Exif.Image.Software")); it != exif.end()) {
                if (isScreenshotSoftware(QString::fromStdString(it->toString()))) {
                    return PhotoKind::Screenshot;
                }
            }

            // Require BOTH camera Make/Model AND real optical camera exposure metadata
            // (so document scanners / MFPs that only write Make/Model are NOT misclassified as Photo).
            const bool hasMake = exif.findKey(Exiv2::ExifKey("Exif.Image.Make")) != exif.end();
            const bool hasModel = exif.findKey(Exiv2::ExifKey("Exif.Image.Model")) != exif.end();
            const bool hasExposure = exif.findKey(Exiv2::ExifKey("Exif.Photo.ExposureTime")) != exif.end()
                || exif.findKey(Exiv2::ExifKey("Exif.Photo.FNumber")) != exif.end()
                || exif.findKey(Exiv2::ExifKey("Exif.Photo.FocalLength")) != exif.end()
                || exif.findKey(Exiv2::ExifKey("Exif.Photo.ISOSpeedRatings")) != exif.end();

            if ((hasMake || hasModel) && hasExposure) {
                return PhotoKind::Photo;
            }
        }

        const Exiv2::XmpData &xmp = image->xmpData();
        if (!xmp.empty()) {
            if (auto it = xmp.findKey(Exiv2::XmpKey("Xmp.xmp.CreatorTool")); it != xmp.end()) {
                if (isScreenshotSoftware(QString::fromStdString(it->toString()))) {
                    return PhotoKind::Screenshot;
                }
            }
        }
#endif
    } catch (...) {
        // Never let a corrupt image crash metadata classification.
    }
    return std::nullopt;
}

} // namespace KdeVisualSearch
