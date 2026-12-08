mod root_background;

use crate::{
    AssetRegistry, DevicePixels, IsZero, RenderImage, Result, SharedString, Size,
    swap_rgba_pa_to_bgra,
};
use collections::HashMap;
use image::Frame;
use resvg::tiny_skia::{Color, Pixmap};
use root_background::root_background;
use skrifa::{FontRef, MetadataProvider};
use smallvec::SmallVec;
use std::{
    hash::Hash,
    sync::{Arc, LazyLock, OnceLock},
};

#[cfg(target_os = "macos")]
const EMOJI_FONT_FAMILIES: &[&str] = &["Apple Color Emoji", ".AppleColorEmojiUI"];

#[cfg(target_os = "windows")]
const EMOJI_FONT_FAMILIES: &[&str] = &["Segoe UI Emoji", "Segoe UI Symbol"];

#[cfg(any(target_os = "linux", target_os = "freebsd"))]
const EMOJI_FONT_FAMILIES: &[&str] = &[
    "Noto Color Emoji",
    "Emoji One",
    "Twitter Color Emoji",
    "JoyPixels",
];

#[cfg(not(any(
    target_os = "macos",
    target_os = "windows",
    target_os = "linux",
    target_os = "freebsd",
)))]
const EMOJI_FONT_FAMILIES: &[&str] = &[];

fn is_emoji_presentation(c: char) -> bool {
    static EMOJI_PRESENTATION_REGEX: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new("\\p{Emoji_Presentation}").unwrap());
    let mut buf = [0u8; 4];
    EMOJI_PRESENTATION_REGEX.is_match(c.encode_utf8(&mut buf))
}

fn font_has_char(db: &usvg::fontdb::Database, id: usvg::fontdb::ID, ch: char) -> bool {
    db.with_face_data(id, |font_data, face_index| {
        FontRef::from_index(font_data, face_index)
            .ok()
            .and_then(|face| face.charmap().map(ch))
            .is_some()
    })
    .unwrap_or(false)
}

fn select_emoji_font(
    ch: char,
    fonts: &[usvg::fontdb::ID],
    db: &usvg::fontdb::Database,
    families: &[&str],
) -> Option<usvg::fontdb::ID> {
    for family_name in families {
        let query = usvg::fontdb::Query {
            families: &[usvg::fontdb::Family::Name(family_name)],
            weight: usvg::fontdb::Weight(400),
            stretch: usvg::fontdb::Stretch::Normal,
            style: usvg::fontdb::Style::Normal,
        };

        let Some(id) = db.query(&query) else {
            continue;
        };

        if fonts.contains(&id) || !font_has_char(db, id, ch) {
            continue;
        }

        return Some(id);
    }

    None
}

/// When rendering SVGs, we render them at twice the size to get a higher-quality result.
pub const SMOOTH_SVG_SCALE_FACTOR: f32 = 2.;

#[derive(Clone, PartialEq, Hash, Eq)]
#[expect(missing_docs)]
pub struct RenderSvgParams {
    pub path: SharedString,
    pub size: Size<DevicePixels>,
}

#[derive(Clone)]
/// A struct holding everything necessary to render SVGs.
pub struct SvgRenderer {
    asset_registry: Arc<AssetRegistry>,
    usvg_options: Arc<usvg::Options>,
    font_resolver: Arc<SvgFontResolver>,
}

/// Resolves SVG text fonts against the system fonts plus GPUI's bundled fonts.
struct SvgFontResolver {
    asset_registry: Arc<AssetRegistry>,
    // Built on first use rather than eagerly at construction time. This avoids
    // the expensive deep-clone of the system font database for code paths that
    // never render SVG text (e.g. tests).
    fonts: OnceLock<SvgFonts>,
}

/// A font database whose faces are addressable by [`usvg::FontKey`].
struct SvgFonts {
    db: usvg::fontdb::Database,
    /// The face a key refers to, indexed by the key's value.
    ids: Vec<usvg::fontdb::ID>,
    keys: HashMap<usvg::fontdb::ID, usvg::FontKey>,
}

impl SvgFonts {
    fn new(db: usvg::fontdb::Database) -> Self {
        let ids: Vec<_> = db.faces().map(|face| face.id).collect();
        let keys = ids
            .iter()
            .enumerate()
            .map(|(index, id)| (*id, usvg::FontKey(index as u64)))
            .collect();
        Self { db, ids, keys }
    }

    fn id(&self, key: usvg::FontKey) -> Option<usvg::fontdb::ID> {
        self.ids.get(usize::try_from(key.0).ok()?).copied()
    }

    fn key(&self, id: usvg::fontdb::ID) -> Option<usvg::FontKey> {
        self.keys.get(&id).copied()
    }

    // The selection `usvg::FontdbResolver` makes.
    fn select_font(&self, font: &usvg::Font) -> Option<usvg::fontdb::ID> {
        let mut families: Vec<_> = font
            .families()
            .iter()
            .map(|family| match family {
                usvg::FontFamily::Serif => usvg::fontdb::Family::Serif,
                usvg::FontFamily::SansSerif => usvg::fontdb::Family::SansSerif,
                usvg::FontFamily::Cursive => usvg::fontdb::Family::Cursive,
                usvg::FontFamily::Fantasy => usvg::fontdb::Family::Fantasy,
                usvg::FontFamily::Monospace => usvg::fontdb::Family::Monospace,
                usvg::FontFamily::Named(name) => usvg::fontdb::Family::Name(name),
            })
            .collect();
        // Use the default font as fallback.
        families.push(usvg::fontdb::Family::Serif);

        self.db.query(&usvg::fontdb::Query {
            families: &families,
            weight: usvg::fontdb::Weight(font.weight()),
            stretch: font.stretch().into(),
            style: font.style().into(),
        })
    }

    // The fallback `usvg::FontdbResolver` makes: any unused face that has the
    // character and shares a style property with the face the text asked for.
    fn select_fallback(&self, ch: char, used: &[usvg::fontdb::ID]) -> Option<usvg::fontdb::ID> {
        let base_face = self.db.face(*used.first()?)?;
        self.db
            .faces()
            .find(|face| {
                !used.contains(&face.id)
                    && (base_face.style == face.style
                        || base_face.weight == face.weight
                        || base_face.stretch == face.stretch)
                    && font_has_char(&self.db, face.id, ch)
            })
            .map(|face| face.id)
    }
}

impl SvgFontResolver {
    fn fonts(&self) -> &SvgFonts {
        static SYSTEM_FONT_DB: LazyLock<usvg::fontdb::Database> = LazyLock::new(|| {
            let mut db = usvg::fontdb::Database::new();
            db.load_system_fonts();
            db
        });

        self.fonts.get_or_init(|| {
            let mut db = SYSTEM_FONT_DB.clone();
            load_bundled_fonts(&self.asset_registry, &mut db);
            fix_generic_font_families(&mut db);
            SvgFonts::new(db)
        })
    }
}

impl usvg::FontResolver for SvgFontResolver {
    fn select_font(&self, font: &usvg::Font) -> Option<usvg::FontKey> {
        let fonts = self.fonts();
        let id = fonts
            .select_font(font)
            .or_else(|| {
                // fontdb doesn't recognize CSS system font keywords like "system-ui"
                // or "ui-sans-serif", so fall back to sans-serif before any face.
                fonts.db.query(&usvg::fontdb::Query {
                    families: &[usvg::fontdb::Family::SansSerif],
                    ..Default::default()
                })
            })
            .or_else(|| fonts.db.faces().next().map(|face| face.id))?;
        fonts.key(id)
    }

    fn select_fallback(
        &self,
        ch: char,
        _: &usvg::Font,
        used: &[usvg::FontKey],
    ) -> Option<usvg::FontKey> {
        let fonts = self.fonts();
        let used: SmallVec<[usvg::fontdb::ID; 8]> =
            used.iter().filter_map(|key| fonts.id(*key)).collect();

        let emoji_font = is_emoji_presentation(ch)
            .then(|| select_emoji_font(ch, &used, &fonts.db, EMOJI_FONT_FAMILIES))
            .flatten();
        let id = emoji_font.or_else(|| fonts.select_fallback(ch, &used))?;
        fonts.key(id)
    }

    fn load(&self, key: usvg::FontKey) -> Option<usvg::FontData> {
        let fonts = self.fonts();
        let id = fonts.id(key)?;

        // Share the font data if it is already in memory, otherwise copy it.
        match fonts.db.face_source(id)? {
            (usvg::fontdb::Source::Binary(data), index) => Some(usvg::FontData { data, index }),
            _ => fonts
                .db
                .with_face_data(id, |data, index| usvg::FontData::new(data.to_vec(), index)),
        }
    }
}

/// A parsed SVG document that can be rasterized at any scale.
///
/// Produced by [`SvgRenderer::parse_svg`] and rasterized by
/// [`SvgRenderer::render_parsed`]. Parsing resolves fonts and converts text
/// to paths, so callers that need to rasterize the same SVG at multiple
/// scales should retain this value to avoid re-paying the parse cost.
pub struct ParsedSvg {
    tree: usvg::Tree,
    background: Option<Color>,
}

/// The size in which to rasterize the SVG.
#[derive(Clone, Copy)]
pub enum SvgSize {
    /// A width in device pixels. The SVG retains its aspect ratio.
    Size(Size<DevicePixels>),
    /// An exact width and height in device pixels.
    ExactSize(Size<DevicePixels>),
    /// A logical scaling factor to apply to the size provided by the SVG.
    ScaleFactor(f32),
}

impl From<f32> for SvgSize {
    fn from(scale_factor: f32) -> Self {
        Self::ScaleFactor(scale_factor)
    }
}

impl SvgRenderer {
    /// Creates a new SVG renderer with the provided asset source.
    pub fn new(asset_registry: Arc<AssetRegistry>) -> Self {
        let font_resolver = Arc::new(SvgFontResolver {
            asset_registry: asset_registry.clone(),
            fonts: OnceLock::new(),
        });
        Self {
            asset_registry,
            usvg_options: Arc::new(usvg::Options::default()),
            font_resolver,
        }
    }

    fn resolvers(&self) -> usvg::Resolvers<'_> {
        usvg::Resolvers {
            font: self.font_resolver.as_ref(),
            ..Default::default()
        }
    }

    /// Parses SVG data into a [`ParsedSvg`] that can be rasterized at any scale.
    #[tracing::instrument(skip_all)]
    pub fn parse_svg(&self, bytes: &[u8]) -> Result<ParsedSvg, usvg::Error> {
        // Gzipped SVG: leave the decision, and any decompression, to usvg.
        if bytes.starts_with(&[0x1f, 0x8b]) {
            let tree = usvg::Tree::from_data(bytes, &self.usvg_options, &self.resolvers())?;
            return Ok(ParsedSvg {
                tree,
                background: None,
            });
        }
        // `usvg::Tree::from_data`, split so the background reads the same XML.
        let text = std::str::from_utf8(bytes).map_err(|_| usvg::Error::NotAnUtf8Str)?;
        let options = roxmltree::ParsingOptions {
            allow_dtd: true,
            ..Default::default()
        };
        let document = roxmltree::Document::parse_with_options(text, options)
            .map_err(usvg::Error::ParsingFailed)?;
        Ok(ParsedSvg {
            tree: usvg::Tree::from_xmltree(&document, &self.usvg_options, &self.resolvers())?,
            background: root_background(&document),
        })
    }

    /// Rasterizes a previously parsed SVG into an image buffer.
    #[tracing::instrument(skip_all)]
    pub fn render_parsed(
        &self,
        svg: &ParsedSvg,
        size: impl Into<SvgSize>,
    ) -> Result<Arc<RenderImage>, usvg::Error> {
        let (size, image_scale_factor) = match size.into() {
            SvgSize::Size(size) => (SvgSize::Size(size), 1.0),
            SvgSize::ExactSize(size) => (SvgSize::ExactSize(size), 1.0),
            SvgSize::ScaleFactor(scale_factor) => (
                SvgSize::ScaleFactor(scale_factor * SMOOTH_SVG_SCALE_FACTOR),
                SMOOTH_SVG_SCALE_FACTOR,
            ),
        };
        let pixmap = rasterize_tree(&svg.tree, size, svg.background)?;
        let mut buffer =
            image::ImageBuffer::from_raw(pixmap.width(), pixmap.height(), pixmap.take()).unwrap();

        for pixel in buffer.chunks_exact_mut(4) {
            swap_rgba_pa_to_bgra(pixel);
        }

        let mut image = RenderImage::new(SmallVec::from_const([Frame::new(buffer)]));
        image.scale_factor = image_scale_factor;
        Ok(Arc::new(image))
    }

    /// Renders the given bytes into an image buffer.
    pub fn render_single_frame(
        &self,
        bytes: &[u8],
        scale_factor: f32,
    ) -> Result<Arc<RenderImage>, usvg::Error> {
        let svg = self.parse_svg(bytes)?;
        self.render_parsed(&svg, scale_factor)
    }

    pub(crate) fn render_alpha_mask(
        &self,
        params: &RenderSvgParams,
        bytes: Option<&[u8]>,
    ) -> Result<Option<(Size<DevicePixels>, Vec<u8>)>> {
        anyhow::ensure!(!params.size.is_zero(), "can't render at a zero size");

        let render_pixmap = |bytes| {
            let pixmap = self.render_pixmap(bytes, SvgSize::Size(params.size))?;

            // Convert the pixmap's pixels into an alpha mask.
            let size = Size::new(
                DevicePixels(pixmap.width() as i32),
                DevicePixels(pixmap.height() as i32),
            );
            let alpha_mask = pixmap
                .pixels()
                .iter()
                .map(|p| p.alpha())
                .collect::<Vec<_>>();

            Ok(Some((size, alpha_mask)))
        };

        if let Some(bytes) = bytes {
            render_pixmap(bytes)
        } else if let Some(bytes) = self.asset_registry.load(&params.path) {
            render_pixmap(&bytes)
        } else {
            Ok(None)
        }
    }

    fn render_pixmap(&self, bytes: &[u8], size: SvgSize) -> Result<Pixmap, usvg::Error> {
        let tree = usvg::Tree::from_data(bytes, &self.usvg_options, &self.resolvers())?;
        rasterize_tree(&tree, size, None)
    }
}

fn rasterize_tree(
    tree: &usvg::Tree,
    size: SvgSize,
    background: Option<Color>,
) -> Result<Pixmap, usvg::Error> {
    // Cap the size of the rendered pixmap to avoid texture allocation panics
    // Related issue: #56466
    const MAX_SIZE: f32 = 8192.0;

    let svg_size = tree.size();
    let (mut width, mut height) = match size {
        SvgSize::Size(size) => {
            let scale = i32::from(size.width) as f32 / svg_size.width();
            (svg_size.width() * scale, svg_size.height() * scale)
        }
        SvgSize::ExactSize(size) => (i32::from(size.width) as f32, i32::from(size.height) as f32),
        SvgSize::ScaleFactor(scale) => (svg_size.width() * scale, svg_size.height() * scale),
    };

    if width > MAX_SIZE {
        log::warn!("Attempted to render pixmap where width ({width}) > MAX_SIZE ({MAX_SIZE})");
    }
    if height > MAX_SIZE {
        log::warn!("Attempted to render pixmap where height ({height}) > MAX_SIZE ({MAX_SIZE})");
    }
    let scale = (MAX_SIZE / width).min(MAX_SIZE / height).min(1.0);
    width *= scale;
    height *= scale;

    // Render the SVG to a pixmap with the specified width and height.
    let mut pixmap = resvg::tiny_skia::Pixmap::new(width as u32, height as u32)
        .ok_or(usvg::Error::InvalidSize)?;
    if let Some(background) = background {
        pixmap.fill(background);
    }

    let transform = resvg::tiny_skia::Transform::from_scale(
        width / svg_size.width(),
        height / svg_size.height(),
    );

    resvg::render(tree, transform, &mut pixmap.as_mut());

    Ok(pixmap)
}

fn load_bundled_fonts(asset_database: &AssetRegistry, db: &mut usvg::fontdb::Database) {
    let font_paths = [
        "fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf",
        "fonts/lilex/Lilex-Regular.ttf",
    ];
    for path in font_paths {
        match asset_database.load(path) {
            Some(data) => db.load_font_data(data.into_owned()),
            None => log::warn!("Bundled font not found: {path}"),
        }
    }
}

// fontdb defaults generic families to Microsoft fonts ("Arial", "Times New Roman")
// which aren't installed on most Linux systems. fontconfig normally overrides these,
// but when it fails the defaults remain and all generic family queries return None.
// We always set the generic families to our bundled fonts to ensure consistent
// rendering across platforms.
fn fix_generic_font_families(db: &mut usvg::fontdb::Database) {
    // Always use our bundled fonts for generic families, overriding any system defaults
    db.set_sans_serif_family("IBM Plex Sans");
    // No serif font bundled; use sans-serif as best available fallback.
    db.set_serif_family("IBM Plex Sans");
    db.set_monospace_family("Lilex");
    db.set_cursive_family("IBM Plex Sans");
    db.set_fantasy_family("IBM Plex Sans");
}

#[cfg(all(test, feature = "font-kit"))]
mod tests {
    use super::*;
    use usvg::fontdb::{Database, Family, Query};

    #[test]
    fn renders_parsed_svg_at_requested_size() -> Result<()> {
        let renderer = SvgRenderer::new(Arc::new(AssetRegistry::default()));
        let svg = renderer.parse_svg(
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="24pt" height="12pt"></svg>"#,
        )?;
        let requested_size = Size::new(DevicePixels(24), DevicePixels(12));
        let image = renderer.render_parsed(&svg, SvgSize::ExactSize(requested_size))?;

        assert_eq!(image.size(0), requested_size);
        Ok(())
    }

    #[test]
    fn preserves_aspect_ratio_for_width_constrained_size() -> Result<()> {
        let renderer = SvgRenderer::new(Arc::new(AssetRegistry::default()));
        let svg = renderer.parse_svg(
            br#"<svg xmlns="http://www.w3.org/2000/svg" width="24pt" height="12pt"></svg>"#,
        )?;
        let image = renderer.render_parsed(
            &svg,
            SvgSize::Size(Size::new(DevicePixels(24), DevicePixels(24))),
        )?;

        assert_eq!(image.size(0), Size::new(DevicePixels(24), DevicePixels(12)));
        Ok(())
    }

    // Top-left pixel of an 8x8 render as straight-alpha BGRA.
    fn corner_pixel(svg: &str) -> [u8; 4] {
        let renderer = SvgRenderer::new(Arc::new(AssetRegistry::default()));
        let svg = renderer.parse_svg(svg.as_bytes()).expect("parse svg");
        let size = Size::new(DevicePixels(8), DevicePixels(8));
        let image = renderer
            .render_parsed(&svg, SvgSize::ExactSize(size))
            .expect("render svg");
        image.as_bytes(0).expect("frame")[..4].try_into().unwrap()
    }

    fn with_style(style: &str) -> String {
        format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8" style="{style}"><rect x="4" y="4" width="4" height="4" fill="red"/></svg>"#
        )
    }

    #[test]
    fn paints_root_css_background() {
        // star-history.com charts draw black ink on `background:#fff`.
        assert_eq!(
            corner_pixel(&with_style("stroke-width:3;background:#fff")),
            [255, 255, 255, 255]
        );
        // BGRA order.
        assert_eq!(
            corner_pixel(&with_style("background-color: rgb(0, 0, 255)")),
            [255, 0, 0, 255]
        );
        let sheet = r#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><style>svg { background: #123456 }</style></svg>"#;
        assert_eq!(corner_pixel(sheet), [0x56, 0x34, 0x12, 255]);
    }

    #[test]
    fn root_without_background_stays_transparent() {
        assert_eq!(corner_pixel(&with_style(""))[3], 0);
        // Only the root counts; a background on a child is not a canvas fill.
        let nested = r#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><g style="background:#fff"/></svg>"#;
        assert_eq!(corner_pixel(nested)[3], 0);
    }

    #[test]
    fn alpha_mask_ignores_root_background() -> Result<()> {
        // `svg()` icons are one-colour masks: a filled canvas would make them squares.
        let renderer = SvgRenderer::new(Arc::new(AssetRegistry::default()));
        let size = Size::new(DevicePixels(8), DevicePixels(8));
        let params = RenderSvgParams {
            path: SharedString::default(),
            size,
        };
        let svg = with_style("background:#fff");
        let (_, mask) = renderer
            .render_alpha_mask(&params, Some(svg.as_bytes()))?
            .expect("mask");
        assert_eq!(mask[0], 0);
        assert_eq!(mask[mask.len() - 1], 255);
        Ok(())
    }

    fn db_with_bundled_fonts() -> Database {
        let mut db = Database::new();
        db.load_font_data(gpui_fonts::IBM_PLEX.to_vec());
        db.load_font_data(gpui_fonts::LILEX.to_vec());
        db
    }

    #[test]
    fn text_uses_resolved_and_fallback_fonts() -> Result<()> {
        let mut db = db_with_bundled_fonts();
        fix_generic_font_families(&mut db);
        let font_resolver = SvgFontResolver {
            asset_registry: Arc::new(AssetRegistry::default()),
            fonts: OnceLock::from(SvgFonts::new(db)),
        };
        let resolvers = usvg::Resolvers {
            font: &font_resolver,
            ..Default::default()
        };
        let render = |family: &str, text: &str| -> Result<Vec<u8>> {
            let svg = format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="48"><text x="8" y="32" font-family="{family}" font-size="24">{text}</text></svg>"#
            );
            let tree =
                usvg::Tree::from_data(svg.as_bytes(), &usvg::Options::default(), &resolvers)?;
            Ok(rasterize_tree(&tree, SvgSize::ScaleFactor(1.0), None)?.take())
        };

        let plex = render("IBM Plex Sans", "Hi")?;
        assert!(plex.iter().any(|byte| *byte != 0));
        assert!(plex != render("Lilex", "Hi")?);
        // No face is named after the CSS keyword; a generic family stands in.
        assert!(render("system-ui", "Hi")? == plex);
        // IBM Plex Sans lacks the box-drawing glyph, so Lilex has to supply it.
        let box_drawing = render("Lilex", "\u{2502}")?;
        assert!(box_drawing.iter().any(|byte| *byte != 0));
        assert!(render("IBM Plex Sans", "\u{2502}")? == box_drawing);
        Ok(())
    }

    #[test]
    fn text_with_split_glyph_clusters_in_mixed_fonts_does_not_panic() {
        let font_resolver = usvg::FontdbResolver::new(db_with_bundled_fonts);
        let resolvers = usvg::Resolvers {
            font: &font_resolver,
            ..Default::default()
        };

        // A base letter followed by a stack of combining marks. Under HarfBuzz's
        // default cluster merging every mark glyph shares the base's byte index,
        // which is the "glyph splitting" condition that triggered the panic. The
        // chunk must use two different fonts so the buggy merge path runs.
        let zalgo = "e\u{0301}\u{0302}\u{0303}\u{0304}\u{0306}\u{0307}\u{0308}\u{030a}";
        let svg = format!(
            r#"<svg viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg"><text font-family="Lilex" font-size="32">{zalgo}<tspan font-family="IBM Plex Sans">{zalgo}</tspan></text></svg>"#
        );

        // Before the fix this aborts via panic with a message like
        // "removal index (is 5) should be < len (is 5)".
        usvg::Tree::from_data(svg.as_bytes(), &usvg::Options::default(), &resolvers)
            .expect("SVG with mixed-font text should parse");
    }

    #[test]
    fn test_is_emoji_presentation() {
        let cases = [
            ("a", false),
            ("Z", false),
            ("1", false),
            ("#", false),
            ("*", false),
            ("漢", false),
            ("中", false),
            ("カ", false),
            ("©", false),
            ("♥", false),
            ("😀", true),
            ("✅", true),
            ("🇺🇸", true),
            // SVG fallback is not cluster-aware yet
            ("©️", false),
            ("♥️", false),
            ("1️⃣", false),
        ];
        for (s, expected) in cases {
            assert_eq!(
                is_emoji_presentation(s.chars().next().unwrap()),
                expected,
                "for char {:?}",
                s
            );
        }
    }

    #[test]
    fn fix_generic_font_families_sets_all_families() {
        let mut db = db_with_bundled_fonts();
        fix_generic_font_families(&mut db);

        let families = [
            Family::SansSerif,
            Family::Serif,
            Family::Monospace,
            Family::Cursive,
            Family::Fantasy,
        ];

        for family in families {
            let query = Query {
                families: &[family],
                ..Default::default()
            };
            assert!(
                db.query(&query).is_some(),
                "Expected generic family {family:?} to resolve after fix_generic_font_families"
            );
        }
    }

    #[test]
    fn test_select_emoji_font_skips_family_without_glyph() {
        let mut db = db_with_bundled_fonts();

        let ibm_plex_sans = db
            .query(&usvg::fontdb::Query {
                families: &[usvg::fontdb::Family::Name("IBM Plex Sans")],
                weight: usvg::fontdb::Weight(400),
                stretch: usvg::fontdb::Stretch::Normal,
                style: usvg::fontdb::Style::Normal,
            })
            .unwrap();
        let lilex = db
            .query(&usvg::fontdb::Query {
                families: &[usvg::fontdb::Family::Name("Lilex")],
                weight: usvg::fontdb::Weight(400),
                stretch: usvg::fontdb::Stretch::Normal,
                style: usvg::fontdb::Style::Normal,
            })
            .unwrap();
        let selected = select_emoji_font('│', &[], &db, &["IBM Plex Sans", "Lilex"]).unwrap();

        assert_eq!(selected, lilex);
        assert!(!font_has_char(&db, ibm_plex_sans, '│'));
        assert!(font_has_char(&db, selected, '│'));
    }

    #[test]
    fn fix_generic_font_families_monospace_resolves_to_lilex() {
        let mut db = db_with_bundled_fonts();
        fix_generic_font_families(&mut db);

        let query = Query {
            families: &[Family::Monospace],
            ..Default::default()
        };
        let id = db.query(&query).expect("Monospace should resolve");
        let face = db.face(id).expect("Face should exist");
        assert!(
            face.families.iter().any(|(name, _)| name.contains("Lilex")),
            "Monospace should map to Lilex, got {:?}",
            face.families
        );
    }
}
