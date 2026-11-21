use std::{
    collections::{HashMap, VecDeque},
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

use eframe::egui::{
    self, Color32, ColorImage, CornerRadius, FontId, Frame, Margin, Mesh, Pos2, Rect, RichText,
    Sense, Shape, Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, Vec2,
    epaint::{PathShape, PathStroke, RectShape, Vertex},
};

const PORTRAIT_CACHE_LIMIT: usize = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThemeMode {
    #[default]
    Dark,
    Light,
}

impl ThemeMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Dark => "Dark",
            Self::Light => "Light",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }

    pub fn from_str_lossy(value: &str) -> Self {
        if value.eq_ignore_ascii_case("light") {
            Self::Light
        } else {
            Self::Dark
        }
    }

    pub fn toggle(&mut self) {
        *self = match self {
            Self::Dark => Self::Light,
            Self::Light => Self::Dark,
        };
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub page: Color32,
    pub paper: Color32,
    pub tint: Color32,
    pub line: Color32,
    pub ink: Color32,
    pub muted: Color32,
    pub accent: Color32,
    pub accent_soft: Color32,
    pub on_accent: Color32,
    pub live: Color32,
    pub warning: Color32,
    pub error: Color32,
    pub chart: Color32,
    pub chart_fill: Color32,
    pub backdrop: Color32,
}

impl Palette {
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Dark => Self {
                page: Color32::from_rgb(25, 23, 31),
                paper: Color32::from_rgb(34, 32, 42),
                tint: Color32::from_rgb(48, 40, 63),
                line: Color32::from_rgb(64, 57, 74),
                ink: Color32::from_rgb(243, 239, 250),
                muted: Color32::from_rgb(188, 180, 200),
                accent: Color32::from_rgb(195, 168, 242),
                accent_soft: Color32::from_rgba_unmultiplied(195, 168, 242, 42),
                on_accent: Color32::from_rgb(36, 25, 53),
                live: Color32::from_rgb(143, 219, 179),
                warning: Color32::from_rgb(240, 195, 128),
                error: Color32::from_rgb(255, 158, 174),
                chart: Color32::from_rgb(130, 100, 200),
                chart_fill: Color32::from_rgba_unmultiplied(130, 100, 200, 52),
                backdrop: Color32::from_rgba_unmultiplied(14, 12, 18, 175),
            },
            ThemeMode::Light => Self {
                page: Color32::from_rgb(250, 249, 252),
                paper: Color32::from_rgb(255, 255, 255),
                tint: Color32::from_rgb(240, 235, 250),
                line: Color32::from_rgb(230, 226, 235),
                ink: Color32::from_rgb(36, 35, 43),
                muted: Color32::from_rgb(97, 94, 107),
                accent: Color32::from_rgb(99, 70, 158),
                accent_soft: Color32::from_rgba_unmultiplied(99, 70, 158, 30),
                on_accent: Color32::from_rgb(255, 255, 255),
                live: Color32::from_rgb(39, 104, 73),
                warning: Color32::from_rgb(134, 85, 22),
                error: Color32::from_rgb(167, 46, 67),
                chart: Color32::from_rgb(99, 70, 158),
                chart_fill: Color32::from_rgba_unmultiplied(99, 70, 158, 38),
                backdrop: Color32::from_rgba_unmultiplied(24, 21, 34, 125),
            },
        }
    }
}

pub fn apply_theme(ctx: &egui::Context, mode: ThemeMode) -> Palette {
    let p = Palette::for_mode(mode);
    let mut visuals = match mode {
        ThemeMode::Dark => egui::Visuals::dark(),
        ThemeMode::Light => egui::Visuals::light(),
    };
    visuals.panel_fill = p.page;
    visuals.window_fill = p.paper;
    visuals.extreme_bg_color = p.page;
    visuals.faint_bg_color = p.tint;
    visuals.override_text_color = Some(p.ink);
    visuals.hyperlink_color = p.accent;
    visuals.warn_fg_color = p.warning;
    visuals.error_fg_color = p.error;
    visuals.selection.bg_fill = p.accent;
    visuals.selection.stroke = Stroke::new(1.0, p.on_accent);
    visuals.window_corner_radius = CornerRadius::same(16);
    visuals.window_stroke = Stroke::new(1.0, p.line);
    visuals.menu_corner_radius = CornerRadius::same(12);
    visuals.slider_trailing_fill = true;

    visuals.widgets.noninteractive.bg_fill = p.paper;
    visuals.widgets.noninteractive.weak_bg_fill = p.paper;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.line);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.ink);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(10);

    visuals.widgets.inactive.bg_fill = p.page;
    visuals.widgets.inactive.weak_bg_fill = p.page;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, p.line);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, p.ink);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(10);

    visuals.widgets.hovered.bg_fill = p.tint;
    visuals.widgets.hovered.weak_bg_fill = p.tint;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, p.ink);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(10);

    visuals.widgets.active.bg_fill = p.accent_soft;
    visuals.widgets.active.weak_bg_fill = p.accent_soft;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, p.ink);
    visuals.widgets.active.corner_radius = CornerRadius::same(10);

    visuals.widgets.open.bg_fill = p.tint;
    visuals.widgets.open.weak_bg_fill = p.tint;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, p.ink);
    visuals.widgets.open.corner_radius = CornerRadius::same(10);

    ctx.set_visuals(visuals);
    ctx.style_mut(|style| {
        style.spacing.item_spacing = Vec2::new(10.0, 8.0);
        style.spacing.button_padding = Vec2::new(12.0, 6.0);
        style.spacing.slider_width = 160.0;
        style.spacing.combo_width = 180.0;
    });
    p
}

pub fn card_frame(palette: &Palette, tinted: bool) -> Frame {
    Frame::new()
        .fill(if tinted { palette.tint } else { palette.paper })
        .stroke(Stroke::new(1.0, palette.line))
        .corner_radius(CornerRadius::same(16))
        .inner_margin(Margin::same(18))
}

pub fn subcard_frame(palette: &Palette) -> Frame {
    Frame::new()
        .fill(palette.paper)
        .stroke(Stroke::new(1.0, palette.line))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(10))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PillStyle {
    Primary,
    Secondary,
    Active,
    Danger,
}

pub fn pill_button(
    ui: &mut Ui,
    palette: &Palette,
    label: &str,
    style: PillStyle,
    enabled: bool,
) -> egui::Response {
    let font = FontId::proportional(13.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), palette.ink);
    let desired = Vec2::new(galley.size().x + 24.0, (galley.size().y + 12.0).max(30.0));
    let (rect, response) = ui.allocate_exact_size(
        desired,
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled, label));
    if enabled && response.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    let (fill, stroke, text_color) = match style {
        PillStyle::Primary => {
            if !enabled {
                (palette.line, Stroke::NONE, palette.muted)
            } else if response.hovered() || response.is_pointer_button_down_on() {
                (palette.accent, Stroke::NONE, palette.on_accent)
            } else {
                (palette.ink, Stroke::NONE, palette.paper)
            }
        }
        PillStyle::Secondary => {
            if !enabled {
                (palette.page, Stroke::new(1.0, palette.line), palette.muted)
            } else if response.hovered() {
                (palette.tint, Stroke::new(1.0, palette.accent), palette.ink)
            } else {
                (palette.paper, Stroke::new(1.0, palette.line), palette.ink)
            }
        }
        PillStyle::Active => {
            if !enabled {
                (palette.line, Stroke::NONE, palette.muted)
            } else if response.hovered() {
                (
                    palette.accent.gamma_multiply(0.92),
                    Stroke::NONE,
                    palette.on_accent,
                )
            } else {
                (palette.accent, Stroke::NONE, palette.on_accent)
            }
        }
        PillStyle::Danger => {
            let tint = palette.error.gamma_multiply(0.16);
            if !enabled {
                (palette.page, Stroke::new(1.0, palette.line), palette.muted)
            } else if response.hovered() {
                (
                    palette.error.gamma_multiply(0.28),
                    Stroke::new(1.0, palette.error),
                    palette.error,
                )
            } else {
                (
                    tint,
                    Stroke::new(1.0, palette.error.gamma_multiply(0.7)),
                    palette.error,
                )
            }
        }
    };

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::same(20), fill);
        if stroke != Stroke::NONE {
            painter.rect_stroke(rect, CornerRadius::same(20), stroke, StrokeKind::Inside);
        }
        let text_galley = ui
            .painter()
            .layout_no_wrap(label.to_owned(), font, text_color);
        let text_pos = rect.center() - text_galley.size() * 0.5;
        painter.galley(text_pos, text_galley, text_color);
        if enabled && response.has_focus() {
            let focus_color = if style == PillStyle::Active {
                palette.ink
            } else {
                palette.accent
            };
            painter.rect_stroke(
                rect.expand(2.0),
                CornerRadius::same(22),
                Stroke::new(2.0, focus_color),
                StrokeKind::Outside,
            );
        }
    }

    response
}

pub fn paint_truncated_text(
    painter: &egui::Painter,
    pos: Pos2,
    max_width: f32,
    text: &str,
    font: FontId,
    color: Color32,
) {
    let max_width = max_width.max(1.0);
    let galley = painter.layout_no_wrap(text.to_owned(), font.clone(), color);
    let clip = Rect::from_min_size(pos, Vec2::new(max_width, galley.size().y + 2.0));
    let clipped = painter.with_clip_rect(clip);
    if galley.size().x <= max_width {
        clipped.galley(pos, galley, color);
        return;
    }

    let boundaries: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    let mut low = 0usize;
    let mut high = boundaries.len();
    let mut best = String::from("…");
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        let end = boundaries.get(mid).copied().unwrap_or(text.len());
        let candidate = format!("{}…", &text[..end]);
        let candidate_galley = painter.layout_no_wrap(candidate.clone(), font.clone(), color);
        if candidate_galley.size().x <= max_width {
            best = candidate;
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    let truncated = painter.layout_no_wrap(best, font, color);
    clipped.galley(pos, truncated, color);
}

pub fn badge(ui: &mut Ui, palette: &Palette, text: &str, fg: Color32) {
    Frame::new()
        .fill(palette.page)
        .stroke(Stroke::new(1.0, palette.line))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.5).color(fg).strong());
        });
}

pub fn paint_brand_icon(ui: &mut Ui, palette: &Palette, size: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let painter = ui.painter();
    let radius = (size * 0.3).round().clamp(4.0, 20.0) as u8;
    painter.rect_filled(rect, CornerRadius::same(radius), palette.tint);
    painter.rect_stroke(
        rect,
        CornerRadius::same(radius),
        Stroke::new(1.0, palette.line),
        StrokeKind::Inside,
    );

    let heights = [0.34_f32, 0.58, 0.78, 0.52, 0.38];
    let bar_w = (size * 0.095).max(2.0);
    let gap = (size * 0.065).max(1.5);
    let total_w = heights.len() as f32 * bar_w + (heights.len() - 1) as f32 * gap;
    let start_x = rect.center().x - total_w * 0.5;
    for (i, &h_frac) in heights.iter().enumerate() {
        let h = size * h_frac * 0.72;
        let x = start_x + i as f32 * (bar_w + gap);
        let bar = Rect::from_min_max(
            Pos2::new(x, rect.center().y - h * 0.5),
            Pos2::new(x + bar_w, rect.center().y + h * 0.5),
        );
        let color = if i == 2 {
            palette.accent
        } else {
            palette.ink.gamma_multiply(0.85)
        };
        painter.rect_filled(bar, CornerRadius::same(3), color);
    }
}

pub fn paint_voice_placeholder(
    painter: &egui::Painter,
    rect: Rect,
    palette: &Palette,
    active: bool,
    radius: u8,
) {
    let bg = if active { palette.tint } else { palette.page };
    painter.rect_filled(rect, CornerRadius::same(radius), bg);

    let heights = [0.26_f32, 0.44, 0.66, 0.84, 0.54, 0.72, 0.38];
    let bar_w = (rect.width() * 0.055).clamp(2.5, 8.0);
    let gap = (rect.width() * 0.04).clamp(2.0, 6.0);
    let total_w = heights.len() as f32 * bar_w + (heights.len() - 1) as f32 * gap;
    let start_x = rect.center().x - total_w * 0.5;
    let max_h = rect.height() * 0.46;
    for (i, &frac) in heights.iter().enumerate() {
        let h = (max_h * frac).max(4.0);
        let x = start_x + i as f32 * (bar_w + gap);
        let bar = Rect::from_min_max(
            Pos2::new(x, rect.center().y - h * 0.5),
            Pos2::new(x + bar_w, rect.center().y + h * 0.5),
        );
        let color = if active || i == 3 {
            palette.accent.gamma_multiply(0.9)
        } else {
            palette.muted.gamma_multiply(0.45)
        };
        painter.rect_filled(bar, CornerRadius::same(4), color);
    }
}

pub fn paint_portrait(
    painter: &egui::Painter,
    rect: Rect,
    texture: Option<&TextureHandle>,
    palette: &Palette,
    active: bool,
    radius: u8,
) {
    let Some(texture) = texture else {
        paint_voice_placeholder(painter, rect, palette, active, radius);
        return;
    };
    let [tw, th] = texture.size();
    if tw == 0 || th == 0 || rect.width() <= 0.0 || rect.height() <= 0.0 {
        paint_voice_placeholder(painter, rect, palette, active, radius);
        return;
    }

    let img_aspect = tw as f32 / th as f32;
    let rect_aspect = rect.width() / rect.height();
    let uv = if img_aspect > rect_aspect {
        let keep = rect_aspect / img_aspect;
        let pad = (1.0 - keep) * 0.5;
        Rect::from_min_max(Pos2::new(pad, 0.0), Pos2::new(1.0 - pad, 1.0))
    } else {
        let keep = img_aspect / rect_aspect;
        let pad = (1.0 - keep) * 0.5;
        Rect::from_min_max(Pos2::new(0.0, pad), Pos2::new(1.0, 1.0 - pad))
    };

    painter.rect_filled(rect, CornerRadius::same(radius), palette.page);
    painter.add(Shape::Rect(
        RectShape::filled(rect, CornerRadius::same(radius), Color32::WHITE)
            .with_texture(texture.id(), uv),
    ));
}

pub fn paint_sparkline(ui: &mut Ui, palette: &Palette, samples: &[f32], budget_ms: f32) {
    let desired = Vec2::new(ui.available_width(), 44.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }

    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(10), palette.paper);
    painter.rect_stroke(
        rect,
        CornerRadius::same(10),
        Stroke::new(1.0, palette.line),
        StrokeKind::Inside,
    );

    let plot = rect.shrink2(Vec2::new(6.0, 5.0));
    let peak_sample = samples.iter().copied().fold(0.0_f32, f32::max);
    let max_ms = peak_sample.max(budget_ms * 1.15).max(20.0);

    if budget_ms > 0.0 {
        let frac = (budget_ms / max_ms).clamp(0.0, 1.0);
        let y = plot.bottom() - frac * plot.height();
        painter.extend(Shape::dashed_line(
            &[Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
            Stroke::new(1.0, palette.warning.gamma_multiply(0.8)),
            4.0,
            3.0,
        ));
    }

    if samples.len() < 2 {
        let text = painter.layout_no_wrap(
            "Timing history appears during live conversion".to_owned(),
            FontId::proportional(11.0),
            palette.muted,
        );
        painter.galley(rect.center() - text.size() * 0.5, text, palette.muted);
        return;
    }

    if budget_ms > 0.0 {
        painter.text(
            plot.right_top(),
            egui::Align2::RIGHT_TOP,
            format!("budget {budget_ms:.0} ms"),
            FontId::proportional(10.0),
            palette.muted,
        );
    }

    let count = samples.len();
    let mut points = Vec::with_capacity(count);
    for (idx, &val) in samples.iter().enumerate() {
        let x = plot.left() + plot.width() * (idx as f32 / (count - 1) as f32);
        let y = plot.bottom() - (val.clamp(0.0, max_ms) / max_ms) * plot.height();
        points.push(Pos2::new(x, y));
    }

    let mut mesh = Mesh::default();
    for (idx, &pt) in points.iter().enumerate() {
        let top = pt;
        let bot = Pos2::new(pt.x, plot.bottom());
        let base = mesh.vertices.len() as u32;
        mesh.vertices.push(Vertex {
            pos: top,
            uv: Pos2::ZERO,
            color: palette.chart_fill,
        });
        mesh.vertices.push(Vertex {
            pos: bot,
            uv: Pos2::ZERO,
            color: Color32::TRANSPARENT,
        });
        if idx > 0 {
            let prev = base - 2;
            mesh.indices
                .extend_from_slice(&[prev, prev + 1, base, base, prev + 1, base + 1]);
        }
    }
    painter.add(Shape::mesh(mesh));

    let latest = samples.last().copied().unwrap_or(0.0);
    let line_color = if budget_ms > 0.0 && latest > budget_ms {
        palette.error
    } else if budget_ms > 0.0 && latest > budget_ms / 1.2 {
        palette.warning
    } else {
        palette.chart
    };
    painter.add(Shape::Path(PathShape::line(
        points,
        PathStroke::new(1.8, line_color),
    )));
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct CacheKey {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
}

#[derive(Default)]
pub struct PortraitCache {
    entries: HashMap<CacheKey, Option<TextureHandle>>,
    order: VecDeque<CacheKey>,
}

impl PortraitCache {
    pub fn get_or_load(&mut self, ctx: &egui::Context, path: &Path) -> Option<TextureHandle> {
        let Ok(meta) = fs::metadata(path) else {
            return None;
        };
        let key = CacheKey {
            path: path.to_path_buf(),
            len: meta.len(),
            modified: meta.modified().ok(),
        };
        if let Some(cached) = self.entries.get(&key) {
            return cached.clone();
        }
        let texture = load_portrait_texture(ctx, path);
        if self.order.len() >= PORTRAIT_CACHE_LIMIT
            && let Some(evicted) = self.order.pop_front()
        {
            self.entries.remove(&evicted);
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, texture.clone());
        texture
    }

    pub fn invalidate(&mut self, path: &Path) {
        self.entries.retain(|key, _| key.path != path);
        self.order.retain(|key| key.path != path);
    }
}

fn load_portrait_texture(ctx: &egui::Context, path: &Path) -> Option<TextureHandle> {
    let image = image::open(path).ok()?.thumbnail(512, 512).to_rgba8();
    let (width, height) = image.dimensions();
    if width == 0 || height == 0 {
        return None;
    }
    let color_image = ColorImage::from_rgba_unmultiplied(
        [width as usize, height as usize],
        image.as_raw(),
    );
    Some(ctx.load_texture(
        format!("slot-portrait:{}", path.display()),
        color_image,
        TextureOptions::LINEAR,
    ))
}

pub fn volume_to_db(volume: f32) -> f32 {
    if volume <= 0.0 || !volume.is_finite() {
        -90.0
    } else {
        (20.0 * volume.max(1e-5).log10()).clamp(-90.0, 0.0)
    }
}

pub fn format_db(volume: f32) -> String {
    let db = volume_to_db(volume);
    format!("{db:.0} dB")
}
